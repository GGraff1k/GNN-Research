import re
import sys
import pickle
import torch
import spacy
import numpy as np
import torch.nn as nn
from collections import defaultdict
import compress_fasttext
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
import warnings

warnings.filterwarnings("ignore")


class SentimentGAT_PMI(nn.Module):
    def __init__(self, in_dim=300, hidden_dim=128, num_classes=3):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=4, edge_dim=1, dropout=0.2)
        self.gat2 = GATConv(hidden_dim * 4, hidden_dim, heads=1, edge_dim=1, dropout=0.2)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        x = self.gat1(x, edge_index, edge_attr=edge_attr)
        x = torch.relu(x)
        
        x = self.gat2(x, edge_index, edge_attr=edge_attr)
        x = torch.relu(x)
        
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x = torch.cat([x_mean, x_max], dim=1)
        
        return self.fc(x)


class GATSentimentPredictor:
    def __init__(self, model_path="best_model.pt", pmi_path="global_pmi_dict.pkl", fasttext_path="small.bin"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k = 3
        self.label_names = {0: "Нейтральный 😐", 1: "Позитивный 😃", 2: "Негативный 😡"}
        
        self.nlp = spacy.load("ru_core_news_lg", disable=["ner", "parser"])
        self.ft = compress_fasttext.models.CompressedFastTextKeyedVectors.load(fasttext_path)
        
        with open(pmi_path, 'rb') as f:
            self.pmi_dict = pickle.load(f)
            
        self.model = SentimentGAT_PMI().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        self.url_user_re = re.compile(r"http\S+|www\.\S+|@\w+")
        self.punct_re = re.compile(r"[^\w\sа-яё]")
        self.safe_stop_words = set([
            "и", "в", "во", "на", "с", "со", "что", "как", "так", "к", "ко", "по", "из", "у", "то", "за", "от", "об", "о",
            "для", "же", "бы", "или", "ли", "если", "это", "я", "он", "она", "оно", "мы", "вы", "они", "мне", 
            "его", "ее", "их", "меня", "тебя", "нас", "вас", "все", "весь"
        ])

    def process_text(self, text: str) -> list:
        text = str(text).lower()
        text = self.url_user_re.sub(" ", text)
        text = self.punct_re.sub(" ", text)
        doc = self.nlp(text)
        
        processed_words = []
        skip_next = False
        
        for i, token in enumerate(doc):
            if skip_next:
                skip_next = False
                continue
            lemma = token.lemma_

            if lemma not in self.safe_stop_words and len(lemma) > 1 and not token.is_space:
                processed_words.append(lemma)
        return processed_words

    def build_graph(self, words: list):
        n = len(words)
        node_vectors = []
        
        for w in words:   
            vec = self.ft[w] if w in self.ft else np.zeros(300)
            node_vectors.append(vec)
                
        x = torch.tensor(np.array(node_vectors), dtype=torch.float32)

        if n == 0:
            return torch.zeros((1, 300)), torch.tensor([[0], [0]], dtype=torch.long), torch.tensor([[1.0]], dtype=torch.float32)
        elif n == 1:
            return x, torch.tensor([[0], [0]], dtype=torch.long), torch.tensor([[1.0]], dtype=torch.float32)

        adjacency = defaultdict(list)
        for i in range(n):
            for j in range(i + 1, n):
                pair = tuple(sorted([words[i], words[j]]))
                if pair in self.pmi_dict:
                    pmi_val = self.pmi_dict[pair]
                    adjacency[i].append((j, pmi_val))
                    adjacency[j].append((i, pmi_val))

        src, dst, weights = [], [], []
        added_edges = set()

        for i in range(n):
            top_neighbors = sorted(adjacency[i], key=lambda item: item[1], reverse=True)[:self.top_k]
            for j, pmi_val in top_neighbors:
                edge_key = tuple(sorted([i, j]))
                if edge_key not in added_edges:
                    src.extend([i, j])
                    dst.extend([j, i])
                    weights.extend([pmi_val, pmi_val])
                    added_edges.add(edge_key)

        for i in range(n):
            src.append(i)
            dst.append(i)
            weights.append(1.0) 

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

        return x, edge_index, edge_attr

    @torch.no_grad()
    def predict(self, text: str):
        words = self.process_text(text)
        if not words:
            return "Нейтральный 😐", 0, {0: 1.0, 1: 0.0, 2: 0.0}

        x, edge_index, edge_attr = self.build_graph(words)
        batch = torch.zeros(x.size(0), dtype=torch.long) 
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch).to(self.device)
        
        out = self.model(data)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        
        return self.label_names[pred_idx], pred_idx, {i: float(probs[i]) for i in range(3)}

# ==========================================
# 3. Интерактивный CLI
# ==========================================
def print_colored(text, color_code):
    print(f"\033[{color_code}m{text}\033[0m")

def main():
    print_colored("=================================================", "96")
    print_colored("Инициализация нейросети (пожалуйста, подождите)", "93")
    print_colored("=================================================", "96")
    
    try:
        predictor = GATSentimentPredictor()
    except FileNotFoundError as e:
        print_colored(f"\n❌ Ошибка: Не найден файл. Убедитесь, что best_model.pt, global_pmi_dict.pkl и small.bin лежат в одной папке с app.py.\nПодробности: {e}", "91")
        sys.exit(1)

    print_colored("\nМодель успешно загружена и готова к работе!", "92")
    print("Напишите любой текст, чтобы узнать его тональность.")
    print("Для выхода напишите 'выход', 'exit' или 'quit'.\n")

    # Цвета для вывода (0: Желтый, 1: Зеленый, 2: Красный)
    color_map = {0: "93", 1: "92", 2: "91"}

    while True:
        try:
            # Получаем ввод от пользователя
            user_input = input("\033[94mВы:\033[0m ").strip()
            
            # Проверка на выход
            if user_input.lower() in ["выход", "exit", "quit", "q"]:
                print_colored("До свидания! 👋", "96")
                break
                
            if not user_input:
                continue

            # Предсказание
            label, idx, probs = predictor.predict(user_input)
            
            # Формируем красивый вывод
            confidence = probs[idx] * 100
            color = color_map[idx]
            
            print_colored(f"Анализ: {label} (уверенность {confidence:.1f}%)", color)
            print("-" * 50)

        except KeyboardInterrupt:
            # Обработка Ctrl+C
            print_colored("\nДо свидания!", "96")
            break
        except Exception as e:
            print_colored(f"Произошла ошибка при обработке: {e}", "91")

if __name__ == "__main__":
    main()

