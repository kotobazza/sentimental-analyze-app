import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import pickle
import os
import json

import config
from data_loader import get_data




def train_and_save_model():
    """Обучает модель и сохраняет её"""
    
    print("📊 Загрузка данных...")
    texts, labels = texts, labels = get_data(config.DATASOURCE)
    
    print(f"📝 Всего примеров: {len(texts)}")
    print(f"   Позитивных: {labels.count(0)}")
    print(f"   Негативных: {labels.count(1)}")
    print(f"   Нейтральных: {labels.count(2)}")
    
    VOCAB_SIZE = config.VOCAB_SIZE
    MAX_LENGTH = config.MAX_LENGTH  
    EMBEDDING_DIM = config.EMBEDDING_DIM  
    
    print("\n🔤 Токенизация текста...")
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
    tokenizer.fit_on_texts(texts)
    
    print(f"📚 Размер словаря: {len(tokenizer.word_index)} слов")
    
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=MAX_LENGTH, 
                                     padding='post', truncating='post')
    
    X_train, X_test, y_train, y_test = train_test_split(
        padded_sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\n📊 Обучающая выборка: {len(X_train)} примеров")
    print(f"📊 Тестовая выборка: {len(X_test)} примеров")
    
    print("\n🏗️ Создание нейронной сети...")
    model = Sequential([
        Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
        GlobalAveragePooling1D(),
        Dense(16, activation='relu'),  
        Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary() 
    
    print("\n🎓 Обучение модели...")
    history = model.fit(
        X_train, np.array(y_train),
        epochs=config.EPOCHS,  
        validation_data=(X_test, np.array(y_test)),
        verbose=1,
        batch_size=8  
    )
    
    loss, accuracy = model.evaluate(X_test, np.array(y_test))
    print(f"\n✅ Точность на тесте: {accuracy * 100:.2f}%")
    
    print("\n🔍 Проверка предсказаний:")
    test_texts = [
        "Я очень счастлив",
        "Мне плохо и грустно",
        "Сегодня обычный день"
    ]
    
    for text in test_texts:
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_LENGTH, padding='post', truncating='post')
        pred = model.predict(padded, verbose=0)[0]
        predicted_class = np.argmax(pred)
        confidence = pred[predicted_class] * 100
        
        emotion_names = ['Позитив', 'Негатив', 'Нейтрал']
        print(f"   '{text}' → {emotion_names[predicted_class]} ({confidence:.1f}%)")
    
    os.makedirs('models', exist_ok=True)
    model.save('models/dense_model.keras')
    print("\n💾 Модель сохранена")
    
    with open('models/dense_tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("💾 Токенизатор сохранён")
    
    params = {
        'vocab_size': VOCAB_SIZE,
        'max_length': MAX_LENGTH,
        'embedding_dim': EMBEDDING_DIM
    }
    with open('models/dense_params.json', 'w') as f:
        json.dump(params, f)
    print("💾 Параметры сохранены")
    
    print("\n🎉 Обучение завершено!")
    return model, tokenizer


if __name__ == '__main__':
    train_and_save_model()