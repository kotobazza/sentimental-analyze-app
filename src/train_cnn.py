import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Conv1D, GlobalMaxPooling1D, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import pickle
import os
import json
import config
from data_loader import get_data



def train_cnn_model():
    print("📊 Подготовка данных...")
    texts, labels = get_data(config.DATASOURCE)
    
    VOCAB_SIZE = config.VOCAB_SIZE
    MAX_LENGTH = config.MAX_LENGTH
    EMBEDDING_DIM = config.EMBEDDING_DIM
    
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    X_train, X_test, y_train, y_test = train_test_split(
        padded_sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print("🏗️ Создание CNN модели...")
    model = Sequential([
        Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
        # Conv1D ищет локальные паттерны (фразы)
        Conv1D(64, 5, activation='relu'), 
        # GlobalMaxPooling1D выбирает самый важный найденный признак
        GlobalMaxPooling1D(),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    print("\n🎓 Обучение CNN...")
    model.fit(
        X_train, np.array(y_train),
        epochs=config.EPOCHS,
        validation_data=(X_test, np.array(y_test)),
        batch_size=16
    )
    
    loss, accuracy = model.evaluate(X_test, np.array(y_test))
    print(f"\n✅ Точность CNN: {accuracy * 100:.2f}%")
    
    os.makedirs('models', exist_ok=True)
    model.save('models/cnn_model.keras')
    
    with open('models/cnn_tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    params = {'vocab_size': VOCAB_SIZE, 'max_length': MAX_LENGTH}
    with open('models/cnn_params.json', 'w') as f:
        json.dump(params, f)
        
    print("💾 CNN модель сохранена!")

if __name__ == '__main__':
    train_cnn_model()