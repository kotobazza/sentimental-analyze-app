import sys
import os
import pickle
import json
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QTextEdit, QPushButton, QLabel, 
                             QFrame, QMessageBox, QListWidget, QListWidgetItem)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QColor, QIcon, QPixmap
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

import config

class SentimentAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.model = None
        self.tokenizer = None
        self.params = None
        self.analysis_history = []  

        self.emotions = config.EMOTIONS
        
        self.init_ui()
        self.load_model()
    
    def init_ui(self):
        """Инициализация пользовательского интерфейса"""
        self.setWindowTitle('Анализатор эмоций текста 😊😞😐')
        self.setMinimumSize(1000, 700)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)
        

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)
        
        title_label = QLabel('Анализатор эмоций')
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(title_label)
        
        input_label = QLabel('Введите текст:')
        input_label.setStyleSheet('font-size: 13px; font-weight: bold;')
        left_layout.addWidget(input_label)
        
        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText('Введите текст для анализа...')
        self.text_input.setMinimumHeight(120)
        self.text_input.setStyleSheet('''
            QTextEdit {
                border: 2px solid #ddd;
                border-radius: 8px;
                padding: 10px;
                font-size: 13px;
            }
            QTextEdit:focus {
                border: 2px solid #2196F3;
            }
        ''')
        left_layout.addWidget(self.text_input)
        
        # Кнопки
        buttons_layout = QHBoxLayout()
        
        analyze_btn = QPushButton('Анализировать')
        analyze_btn.setStyleSheet('''
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
        ''')
        analyze_btn.clicked.connect(self.analyze_sentiment)
        buttons_layout.addWidget(analyze_btn)
        
        clear_btn = QPushButton('Очистить')
        clear_btn.setStyleSheet('''
            QPushButton {
                background-color: #757575;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #616161;
            }
        ''')
        clear_btn.clicked.connect(self.clear_input)
        buttons_layout.addWidget(clear_btn)
        
        left_layout.addLayout(buttons_layout)
        
        # Разделитель
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        left_layout.addWidget(line)
        
        # Область результатов
        result_label = QLabel('Результат:')
        result_label.setStyleSheet('font-size: 13px; font-weight: bold;')
        left_layout.addWidget(result_label)
        
        self.result_container = QFrame()
        self.result_container.setStyleSheet('''
            QFrame {
                background-color: #f5f5f5;
                border-radius: 12px;
                padding: 20px;
            }
        ''')
        result_layout = QVBoxLayout(self.result_container)
        result_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.emoji_label = QLabel('')
        emoji_font = QFont()
        emoji_font.setPointSize(26)
        
        self.emoji_label.setFont(emoji_font)
        self.emoji_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.emoji_label)
        
        self.emotion_label = QLabel('Готов к анализу')
        emotion_font = QFont()
        emotion_font.setPointSize(16)
        emotion_font.setBold(True)
        self.emotion_label.setFont(emotion_font)
        self.emotion_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.emotion_label)
        
        self.confidence_label = QLabel('')
        confidence_font = QFont()
        confidence_font.setPointSize(12)
        self.confidence_label.setFont(confidence_font)
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.confidence_label)
        
        left_layout.addWidget(self.result_container)
        
        # Правая панель (история)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        
        history_label = QLabel('История анализов:')
        history_label.setStyleSheet('font-size: 14px; font-weight: bold;')
        right_layout.addWidget(history_label)
        
        self.history_list = QListWidget()
        self.history_list.setStyleSheet('''
            QListWidget {
                border: 2px solid #ddd;
                border-radius: 8px;
                padding: 5px;
                font-size: 12px;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #eee;
            }
            QListWidget::item:selected {
                background-color: #e3f2fd;
                color: black;
            }
        ''')
        self.history_list.itemClicked.connect(self.show_history_item)
        right_layout.addWidget(self.history_list)
        
        # Кнопка очистки истории
        clear_history_btn = QPushButton('Очистить историю')
        clear_history_btn.setStyleSheet('''
            QPushButton {
                background-color: #FF5722;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #E64A19;
            }
        ''')
        clear_history_btn.clicked.connect(self.clear_history)
        right_layout.addWidget(clear_history_btn)
        
        main_layout.addWidget(left_panel, stretch=2)
        main_layout.addWidget(right_panel, stretch=1)
        
        self.statusBar().showMessage('Готов к работе | Введите текст и нажмите "Анализировать"')
    
    def load_model(self):
        """Универсальная загрузка модели на основе конфига"""
        try:
            if not os.path.exists(config.MODEL_PATH):
                QMessageBox.warning(
                    self, 
                    'Модель не найдена',
                    f'Файл модели не найден по пути:\n{config.MODEL_PATH}\n\nЗапустите соответствующий скрипт обучения.'
                )
                return
            
            print(f'📦 Загрузка модели типа: {config.MODEL_TYPE}...')
            self.model = tf.keras.models.load_model(config.MODEL_PATH)
            
            with open(config.TOKENIZER_PATH, 'rb') as handle:
                self.tokenizer = pickle.load(handle)
            
            with open(config.PARAMS_PATH, 'r') as f:
                self.params = json.load(f)
            
            print('✅ Модель загружена успешно')
            self.statusBar().showMessage(f'Модель {config.MODEL_TYPE} готова')
            self.emotion_label.setText('Готов к анализу')
            self.emoji_label.setText('👋')
            
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить модель:\n{str(e)}')
    
    def analyze_sentiment(self):
        """Анализ эмоциональной окраски текста"""
        text = self.text_input.toPlainText().strip()
        
        if not text:
            QMessageBox.warning(self, 'Предупреждение', 'Введите текст для анализа')
            return
        
        if self.model is None:
            QMessageBox.warning(self, 'Ошибка', 'Модель не загружена')
            return
        
        try:
            sequence = self.tokenizer.texts_to_sequences([text])
            padded = pad_sequences(
                sequence, 
                maxlen=self.params['max_length'],
                padding='post', 
                truncating='post'
            )
            
            predictions = self.model.predict(padded, verbose=0)[0]
            predicted_class = int(np.argmax(predictions))
            confidence = float(predictions[predicted_class] * 100)
            
            emotion_info = self.emotions[predicted_class]
            
            analysis_result = {
                'text': text[:50] + ('...' if len(text) > 50 else ''),
                'full_text': text,
                'emotion': emotion_info,
                'confidence': confidence,
                'timestamp': self.get_current_time()
            }
            self.analysis_history.append(analysis_result)
            self.update_history_list()
            
            self.update_result(emotion_info, confidence)
            
            self.statusBar().showMessage(
                f'Анализ #{len(self.analysis_history)} завершён: {emotion_info["label"]}'
            )
            
        except Exception as e:
            QMessageBox.critical(
                self,
                'Ошибка анализа',
                f'Произошла ошибка при анализе:\n{str(e)}'
            )
    
    def update_result(self, emotion_info, confidence):
        """Обновление отображения результата"""
        QTimer.singleShot(300, lambda: self._show_result(emotion_info, confidence))
    
    def _show_result(self, emotion_info, confidence):
        """Показать финальный результат"""

        self.emoji_label.setText(emotion_info['emoji'])
        self.emoji_label.setStyleSheet(f'color: {emotion_info["color"]};')
        self.emotion_label.setText(f'{emotion_info["label"]} эмоция')
        self.emotion_label.setStyleSheet(f'color: {emotion_info["color"]};')
        self.confidence_label.setText(f'Уверенность: {confidence:.1f}%')

        pixmap = QPixmap(emotion_info['image'])

        self.emoji_label.setPixmap(
            pixmap.scaled(
                96,
                96,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )
        
        self.result_container.setStyleSheet(f'''
            QFrame {{
                background-color: #f5f5f5;
                border: 2px solid {emotion_info['color']};
                border-radius: 12px;
                padding: 20px;
            }}
        ''')
    
    def update_history_list(self):
        """Обновление списка истории"""
        self.history_list.clear()
        
        for i, item in enumerate(reversed(self.analysis_history[-20:]), 1):
            list_item = QListWidgetItem()
            list_item.setText(
                f"#{len(self.analysis_history) - i + 1} | "
                f"{item['emotion']['emoji']} {item['emotion']['label']} | "
                f"{item['confidence']:.1f}%\n"
                f"{item['text']}"
            )
            list_item.setData(Qt.ItemDataRole.UserRole, len(self.analysis_history) - i)
            self.history_list.addItem(list_item)
    
    def show_history_item(self, item):
        """Показать выбранный элемент из истории"""
        index = item.data(Qt.ItemDataRole.UserRole)
        if 0 <= index < len(self.analysis_history):
            result = self.analysis_history[index]
            self.text_input.setPlainText(result['full_text'])
            self.update_result(result['emotion'], result['confidence'])
    
    def clear_input(self):
        """Очистить поле ввода"""

        self.emoji_label.setPixmap(QPixmap())
        self.emotion_label.setText("Готов к анализу")
        self.emotion_label.setStyleSheet('color: black;')
        
        self.emoji_label.clear()
        self.confidence_label.clear()

        self.result_container.setStyleSheet(f'''
            QFrame {{
                background-color: #f5f5f5;
                border: 0px ;
                border-radius: 12px;
                padding: 20px;
                
            }}
        ''')

        self.text_input.clear()
        self.text_input.setFocus()
        
        self.statusBar().showMessage('Поле ввода очищено')
    
    def clear_history(self):
        """Очистить историю"""
        reply = QMessageBox.question(
            self,
            'Подтверждение',
            'Очистить всю историю анализов?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.analysis_history.clear()
            self.history_list.clear()
            self.statusBar().showMessage('История очищена')
    
    def get_current_time(self):
        """Получить текущее время"""
        from datetime import datetime
        return datetime.now().strftime('%H:%M:%S')


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    window = SentimentAnalyzerApp()
    window.show()
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()