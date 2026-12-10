import re
import sys
import torch
import spacy
import numpy as np
import torch.nn as nn
import networkx as nx
import matplotlib.pyplot as plt
import compress_fasttext
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
import warnings

warnings.filterwarnings("ignore")


class SentimentGNN_FastText(nn.Module):
    def __init__(self, num_relations, in_dim=300, hidden_dim=128, num_classes=3, heads=4, dropout=0.3, edge_dim=32):
        super().__init__()
        self.edge_emb = nn.Embedding(num_relations, edge_dim)

        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, edge_dim=edge_dim)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=edge_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, edge_attr, batch):
        edge_vectors = self.edge_emb(edge_attr)

        x = self.gat1(x, edge_index, edge_attr=edge_vectors)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.gat2(x, edge_index, edge_attr=edge_vectors)
        x = torch.relu(x)

        x = global_mean_pool(x, batch)
        return self.fc(x)


class SyntacticGATPredictor:
    def __init__(self, model_path="best_gnn_model.pt", fasttext_path="small.bin"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # В вашем коде были указаны эти лейблы в конце
        self.label_names = {0: "Нейтральный 😐", 1: "Позитивный 😃", 2: "Негативный 😡"}

        # Загрузка моделей
        try:
            self.ft = compress_fasttext.models.CompressedFastTextKeyedVectors.load(fasttext_path)
        except Exception as e:
            raise FileNotFoundError(f"Не удалось загрузить FastText модель ({fasttext_path}): {e}")

        try:
            # Для синтаксического анализа парсер (parser) ДОЛЖЕН быть включен
            self.nlp = spacy.load("ru_core_news_lg", disable=["lemmatizer", "ner"])
        except OSError:
            raise OSError("Модель spaCy 'ru_core_news_lg' не найдена. Установите её: python -m spacy download ru_core_news_lg")

        # Получаем типы связей из парсера
        if "parser" in self.nlp.pipe_names:
            all_deps = self.nlp.get_pipe("parser").labels
        else:
            all_deps = ['ROOT', 'adj', 'advmod', 'amod', 'nsubj', 'obj', 'punct', 'det', 'prep'] 
            
        self.dep_to_id = {dep: i for i, dep in enumerate(sorted(all_deps))}
        self.num_relations = len(self.dep_to_id)
        # Добавляем +1 для "неизвестной" связи, чтобы избежать IndexError

        self.model = SentimentGNN_FastText(num_relations=self.num_relations).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def preprocess(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"\S+\.\S+/\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def doc_to_graph(self, doc):
        node_vectors = []
        for token in doc:
            vector = self.ft[token.text.lower()] if token.text.lower() in self.ft else np.zeros(300)
            node_vectors.append(vector)
                
        if len(node_vectors) == 0:
            x = torch.zeros((1, 300), dtype=torch.float32)
        else:
            x = torch.tensor(np.array(node_vectors), dtype=torch.float32)

        edges, edge_attrs = [], []
        for token in doc:
            for child in token.children:
                i, j = token.i, child.i
                # Если связь неизвестна, присваиваем ей последний (безопасный) индекс
                rel_id = self.dep_to_id.get(child.dep_, self.num_relations - 1)
                
                edges.append([i, j])
                edge_attrs.append(rel_id)
                edges.append([j, i])
                edge_attrs.append(rel_id)

        if len(edges) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros(0, dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.long)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    @torch.no_grad()
    def predict(self, text: str):
        clean_text = self.preprocess(text)
        if not clean_text:
            return "Нейтральный 😐", 0, {0: 1.0, 1: 0.0, 2: 0.0}

        doc = self.nlp(clean_text)
        graph_data = self.doc_to_graph(doc)
        
        x = graph_data.x.to(self.device)
        edge_index = graph_data.edge_index.to(self.device)
        edge_attr = graph_data.edge_attr.to(self.device)
        batch = torch.zeros(x.size(0), dtype=torch.long).to(self.device)

        logits = self.model(x, edge_index, edge_attr, batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(probs.argmax())

        return self.label_names[pred_idx], pred_idx, {i: float(probs[i]) for i in range(3)}

    def visualize_dependency_graph(self, text: str):
        doc = self.nlp(self.preprocess(text))
        if len(doc) == 0: 
            print("Текст слишком короткий для визуализации.")
            return

        G = nx.DiGraph()
        for i, token in enumerate(doc):
            G.add_node(i, label=token.text, pos=token.pos_)

        for token in doc:
            for child in token.children:
                G.add_edge(token.i, child.i)

        pos = nx.spring_layout(G, k=5, seed=42)
        labels = {i: doc[i].text for i in range(len(doc))}
        
        colors = []
        for i in range(len(doc)):
            p = doc[i].pos_
            colors.append("#FF6B6B" if p == "VERB" else "#4ECDC4" if p in ["NOUN", "PROPN"] else "#FFD166" if p == "ADJ" else "#A0A0A0")

        fig, ax = plt.subplots(figsize=(8, 4))
        nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=800, ax=ax)
        nx.draw_networkx_edges(G, pos, arrows=True, alpha=0.5, ax=ax)
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight="bold", ax=ax)
        ax.set_title(f'Синтаксический граф: "{text}"')
        ax.axis("off")
        plt.show(block=False) # Не блокирует консоль
        plt.pause(0.1)

# ==========================================
# 3. Интерактивный CLI
# ==========================================
def print_colored(text, color_code): 
    print(f"\033[{color_code}m{text}\033[0m")

def main(): 
    print_colored("=================================================", "96") 
    print_colored("Инициализация Синтаксической Нейросети...", "93")
    print_colored("=================================================", "96")

    try:
        predictor = SyntacticGATPredictor(model_path="best_gnn_model.pt", fasttext_path="small.bin")
    except Exception as e:
        print_colored(f"\n❌ Ошибка инициализации: {e}", "91")
        print_colored("Убедитесь, что файлы best_gnn_model.pt и small.bin находятся в папке со скриптом.", "93")
        sys.exit(1)

    print_colored("\nМодель на базе синтаксических графов успешно загружена!", "92")
    print("Напишите текст, чтобы узнать его тональность.")
    print_colored("💡 Фишка: добавьте 'граф: ' перед текстом, чтобы увидеть дерево (напр., 'граф: отличная погода')", "95")
    print("Для выхода напишите 'выход', 'exit' или 'quit'.\n")

    # Цвета вывода (0: Нейтрал - Желтый, 1: Позитив - Зеленый, 2: Негатив - Красный)
    color_map = {0: "93", 1: "92", 2: "91"}

    while True:
        try:
            user_input = input("\033[94mВы:\033[0m ").strip()
            
            if user_input.lower() in ["выход", "exit", "quit", "q"]:
                print_colored("До свидания! 👋", "96")
                break
                
            if not user_input:
                continue
                
            # Проверка на запрос визуализации
            draw_graph = False
            if user_input.lower().startswith("граф:"):
                draw_graph = True
                user_input = user_input[5:].strip()

            if not user_input:
                continue

            # Предсказание
            label, idx, probs = predictor.predict(user_input)
            
            # Вывод результата
            confidence = probs[idx] * 100
            color = color_map.get(idx, "97")
            
            print_colored(f"Анализ:   {label} (уверенность {confidence:.1f}%)", color)
            
            if draw_graph:
                print_colored("Граф строится...", "90")
                predictor.visualize_dependency_graph(user_input)
                
            print("-" * 50)

        except KeyboardInterrupt:
            print_colored("\nДо свидания!", "96")
            break
        except Exception as e:
            print_colored(f"Произошла ошибка при обработке: {e}", "91")

if __name__ == "__main__": 
    main()