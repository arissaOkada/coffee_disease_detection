# Coffee Disease

Sistema para identificação de doenças em plantas de café utilizando técnicas
de aprendizado de máquina.

## Estrutura do projeto

- `coffee_api/`: API responsável por receber imagens e realizar a classificação.
- `coffee_training/`: arquivos utilizados para treinamento do modelo.
- `coffee_saved_models/`: modelo treinado utilizado pelo sistema.

## Dataset

O conjunto de dados utilizado para treinamento foi construído a partir da
combinação de dois datasets públicos de imagens de folhas de café.

Devido ao tamanho do conjunto de dados, superior a 1 GB, as imagens não estão
armazenadas neste repositório.

Datasets utilizados:

Coffee Disease, de Restu Alam Bagaskara (2023)
- https://www.kaggle.com/datasets/restualambagaskara/coffee-disease

Disease and pest in coffee leaves, de Alvaro Leandro Cavalcante Carneiro (2019)
- https://www.kaggle.com/datasets/alvarole/coffee-leaves-disease

Os dois datasets foram combinados para formar um único conjunto de dados.
As imagens foram reorganizadas de acordo com suas respectivas classes,
mantendo uma estrutura de diretórios utilizada durante o treinamento.

## Modelo

O modelo treinado está disponível em:

`coffee_saved_models/model.keras`

## Tecnologias utilizadas

- Python
- TensorFlow
- Keras
- FastAPI
- Jupyter Notebook
