import pandas as pd
import config
from pathlib import Path

def load_local_csv():
    """Загрузка из локального CSV файла"""
    path = config.DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {path}")
    
    df = pd.read_csv(path)
    df['label'] = df['label'].astype(int)

    print(f"✅ Загружено {len(df['text'].tolist())} примеров из {path}")

    return df['text'].tolist(), df['label'].tolist()



# Работает только для 'blinoff/kinopoisk', каждый датасет будет требовать своей собственной конвертации
def load_huggingface(dataset_name, max_samples=5000):
    """
    Загрузка с Hugging Face с автоматическим поиском колонок.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Установите библиотеку datasets: pip install datasets")

    print(f"📥 Загрузка '{dataset_name}'...")
    
    dataset = load_dataset(dataset_name, split=f"train[:{max_samples}]")
    df = dataset.to_pandas()
    
    print(f"🔍 Найденные колонки в датасете: {df.columns.tolist()}")
    
    # 1. Ищем колонку с текстом
    text_col = None
    for candidate in ['text', 'review', 'content', 'body', 'comment']:
        if candidate in df.columns:
            text_col = candidate
            break
    if not text_col:
        for col in df.columns:
            if df[col].dtype == object: 
                text_col = col
                break
                
    label_col = None
    for candidate in ['label', 'rating', 'score', 'sentiment', 'target', 'grade', 'grade3']:
        if candidate in df.columns:
            label_col = candidate
            break
            
    if not text_col or not label_col:
        raise ValueError(f"Не удалось найти колонки с текстом и меткой. Доступны: {df.columns.tolist()}")

    print(f"✅ Используем колонки: Текст='{text_col}', Метка='{label_col}'")
    
    # Переименовываем в стандартные для удобства
    df.rename(columns={text_col: 'text', label_col: 'label'}, inplace=True)
    
    
    # Если это оценки (как на Кинопоиске), конвертируем их в 0, 1, 2
    if 'rating' in df.columns or dataset_name == 'blinoff/kinopoisk':
        def convert_rating(r):
            try:
                r = float(r)
                if r <= 2: return 1 # Негатив
                elif r == 3: return 2 # Нейтрал
                else: return 0      # Позитив
            except:
                return 2 # Если ошибка, считаем нейтральным
        
        df['label'] = df['label'].apply(convert_rating)
    
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(2).astype(int)

    df.dropna(subset=['text', 'label'], inplace=True)
    
    return df['text'].tolist(), df['label'].tolist()



def get_data(source='local'):
    """
    Главная функция. 
    source: 'local' (CSV) или 'hf' (HuggingFace)
    """
    if source == 'huggingface':
        return load_huggingface(config.DATASET_NAME, max_samples=5000)
    else:
        return load_local_csv()