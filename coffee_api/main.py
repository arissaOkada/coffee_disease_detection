from fastapi import FastAPI, File, UploadFile
import uvicorn ##importa o uvicorn para rodar a aplicação
import numpy as np ###importa o numpy para manipular arrays
from io import BytesIO ##fornece
from PIL import Image ##usado para ler imagens
import tensorflow as tf ##importa o tensorflow para usar o modelo treinado
import os
from dotenv import load_dotenv

app = FastAPI()

load_dotenv() ##carrega as variáveis de ambiente do arquivo .env
MODEL = tf.keras.models.load_model(os.getenv("MODEL_PATH")) ##carrega o modelo treinado do caminho especificado na variável de ambiente MODEL_PATH
CLASS_NAMES = ["Red_spider_mite", "Rust", "Healthy"] ##lista com os nomes das classes do modelo

@app.get("/ping")
async def ping():
    return "hi"

##transforma o arquivo em bytes para um array numpy/imagem
def read_file_as_image(data) -> np.ndarray: ##data é a variavel com os bytes do arquivo lido
    image = np.array(Image.open(BytesIO(data))) ##Image.open() lê os bytes como um Pillow Image, e BytesIO(data) transforma os bytes em um objeto de arquivo. np.array() transforma uma Pillow Image em um numpy array
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_image(await file.read())

    img_batch = np.expand_dims(image, 0)

    predictions = MODEL.predict(img_batch) ##recebe um batch de imagens, e não uma única imagem, então precisamos adicionar uma dimensão extra ao array da imagem para que ele seja compatível com o modelo. Isso pode ser feito usando np.expand_dims(image, axis=0) para adicionar uma dimensão extra no início do array.

    predicted_class = CLASS_NAMES[np.argmax(predictions[0])] ##pega a primeira previsão do batch pois há somente uma única imagem no batch. A previsão é um array de probabilidades para cada classe, então predictions[0] retorna o array de probabilidades para a primeira (e única) imagem no batch.
    np.max(predictions[0]) ##retorna a maior probabilidade do array de probabilidades para a primeira (e única) imagem no batch.

    confidence = np.max(predictions[0]) ##retorna a maior probabilidade do array de probabilidades para a primeira (e única) imagem no batch.
    return{
        'class': predicted_class,
        'confidence': float(confidence)
    }

if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8080)