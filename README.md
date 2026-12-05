# EcoSort — classificação de resíduos (Meta III)

Aplicação web do projeto EcoSort (Inteligência Computacional 2026/27, ISEC).
Classifica fotografias de resíduos em 12 classes com um modelo de *transfer learning*
e sugere o ecoponto adequado.

**Aplicação pública:** https://ecosortapp-gn7lwjwblo3vxg8wm9gkum.streamlit.app/

Autores: Bernardo Vasconcelos (2024128419) e Miguel Bernardes (2024134199).

## Funcionalidades
- Carregar uma ou várias imagens (ficheiro) ou tirar uma fotografia com a câmara;
- Mostrar a imagem submetida;
- Classificar com o modelo treinado e guardado em `model/`;
- Mostrar a classe prevista, o destino sugerido e as probabilidades das 12 classes;
- Testar várias imagens seguidas (histórico na barra lateral).
- Avisar quando a confiança é baixa (< 0.70);
- Recusar imagens que não parecem resíduos (distância de Mahalanobis às 12 classes do treino,
  limiar = percentil 99.9 da validação), mostrando a classe mais parecida só como indicação.

Resultados no conjunto de teste (2 325 imagens): accuracy 97.2%, F1 macro 0.961.

## Estrutura
```
app.py                  aplicação Streamlit
requirements.txt        dependências (Streamlit + LiteRT, sem TensorFlow)
modelo.py               carregamento do modelo, pré-processamento e inferência (LiteRT)
model/ecosort.tflite    modelo final em TFLite (2 saídas: probabilidades e distância)
model/model_info.json   classes, entrada, métricas e limiar de recusa
```

## Correr localmente
```
pip install -r requirements.txt
streamlit run app.py
```
