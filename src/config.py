import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATASOURCE = os.getenv('DATASOURCE', 'local')
DATASET_NAME = os.getenv('DATASET_NAME', 'blinoff/kinopoisk')

DATA_DIR = BASE_DIR / 'data'

DATA_DIR.mkdir(exist_ok=True)

DATASET_PATH = DATA_DIR / os.getenv('DATASET_FILENAME', 'dataset.csv')

MODEL_TYPE = os.getenv('MODEL_TYPE', 'simple_dense') 

MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)


EPOCHS = int(os.getenv('EPOCHS', 50))
VOCAB_SIZE = int(os.getenv('VOCAB_SIZE', 5000))
MAX_LENGTH = int(os.getenv('MAX_LENGTH', 50))
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', 32))

if MODEL_TYPE == 'simple_dense':
    MODEL_PATH = MODEL_DIR / 'dense_model.keras'
    TOKENIZER_PATH = MODEL_DIR / 'dense_tokenizer.pickle'
    PARAMS_PATH = MODEL_DIR / 'dense_params.json'
elif MODEL_TYPE == 'lstm':
    MODEL_PATH = MODEL_DIR / 'lstm_model.keras'
    TOKENIZER_PATH = MODEL_DIR / 'lstm_tokenizer.pickle'
    PARAMS_PATH = MODEL_DIR / 'lstm_params.json'
elif MODEL_TYPE == 'cnn':
    MODEL_PATH = MODEL_DIR / 'cnn_model.keras'
    TOKENIZER_PATH = MODEL_DIR / 'cnn_tokenizer.pickle'
    PARAMS_PATH = MODEL_DIR / 'cnn_params.json'


EMOTIONS = {
    0: {
        'label': 'Позитивная',
        'image': 'icons/smile.png',
        'color': '#4CAF50',
        'emoji': '☺'
    },
    1: {
        'label': 'Негативная',
        'image': 'icons/sad-face.png',
        'color': '#F44336',
        'emoji': '⊙'
    },
    2: {
        'label': 'Нейтральная',
        'image': 'icons/confused.png',
        'color': '#9E9E9E',
        'emoji': '☹'
    }
}