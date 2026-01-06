# Tech Challenge - Fase 4: Aplicacao de Analise de Video

Aplicacao para analise de video utilizando tecnicas de visao computacional integradas com o padrao de arquitetura **LangGraph**.

## Funcionalidades

1. **Reconhecimento Facial**: Identifica e marca faces presentes no video usando RetinaFace/OpenCV
2. **Analise de Expressoes Emocionais**: Analisa emocoes faciais usando DeepFace 
3. **Deteccao de Atividades**: Detecta e categoriza atividades usando MediaPipe Pose
4. **Deteccao de Anomalias**: Identifica padroes incomuns como:
   - Mudancas subitas de emocao
   - Movimentos abruptos
   - Poses incomuns
   - Aparecimento/desaparecimento de faces
5. **Geracao de Resumo**: Cria relatorio automatico com estatisticas e descobertas

## Instalacao

1. Clone o repositorio ou baixe os arquivos do projeto

2. Crie e ative um ambiente virtual:
```bash
cd Tech_chalenge
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
# ou
.\venv\Scripts\activate   # Windows
```

3. Instale as dependencias:
```bash
pip install -r requirements.txt
```

## Uso

### Uso Basico

```bash
# Ativar ambiente virtual
source venv/bin/activate

# Executar com video padrao
python -m src.main

# Executar com video especifico
python -m src.main caminho/para/video.mp4
```

## Saida

A aplicacao gera os seguintes arquivos no diretorio de saida:

- **report.json**: Relatorio completo em formato JSON
- **respostas_tech_challenge.txt**: Respostas do Tech Challenge em formato texto
- **annotated_video.mp4**: Video com anotacoes visuais
- **frames/**: Pasta com os frames analisados

### Respostas Tech Challennge

```
1. INFORMACOES DO VIDEO
   Arquivo: Facial_recognition_video.mp4
   Frames analisados: 37
   Duracao: 110.9s

2. RECONHECIMENTO FACIAL
   Faces detectadas: 19

3. ANALISE DE EMOCOES
   Emocao dominante: happy
   - happy: 30.8%
   - neutral: 23.1%
   - sad: 19.2%
   - fear: 11.5%
   - surprise: 11.5%
   - angry: 3.8%

4. ATIVIDADES DETECTADAS
   ['parado', 'em_pe', 'sem_pessoa', 'sentado', 'gesturing', 'em_movimento', 'sitting']

5. ANOMALIAS
   Total: 9
   - Frame 540: unusual_pose
   - Frame 1890: unusual_pose
   - Frame 2070: unusual_pose
   - Frame 2160: unusual_pose
   - Frame 2250: unusual_pose

6. RESUMO
   Video analysis complete. 37 frames analyzed. 19 unique faces detected
   with predominantly happy expressions. Main activities: parado, em_pe,
   sem_pessoa, sentado, gesturing. 9 anomalies detected.
```

### Exemplo de Relatorio (report.json)

```json
{
  "video_info": {
    "filename": "video.mp4",
    "total_frames": 3326,
    "frames_analyzed": 37,
    "fps": 30,
    "duration_seconds": 110.87
  },
  "faces": {
    "total_detections": 26,
    "unique_faces": 19
  },
  "emotions": {
    "distribution": {
      "happy": 30.8,
      "neutral": 23.1,
      "sad": 19.2,
      "fear": 11.5,
      "surprise": 11.5,
      "angry": 3.8
    },
    "dominant_emotion": "happy"
  },
  "activities": {
    "detected": ["parado", "em_pe", "gesturing", "sitting"],
    "timeline": [...]
  },
  "anomalies": {
    "total_count": 9,
    "by_type": {"unusual_pose": 5, "sudden_movement": 4}
  }
}
```

### Video Anotado

Video de saida com anotacoes visuais:
- Caixas verdes ao redor das faces detectadas com IDs
- Rotulos de emocao abaixo de cada face
- Indicador de atividade no canto superior esquerdo
- Alertas de anomalia quando detectados

## Tecnologias Utilizadas

- **LangGraph**: Orquestracao de pipeline seguindo padrao de execucao em grafo
- **OpenCV**: I/O de video e deteccao facial (Haar Cascades)
- **RetinaFace**: Deteccao facial de alta precisao
- **DeepFace**: Reconhecimento de emocoes faciais
- **MediaPipe**: Estimativa de pose corporal para deteccao de atividades

## Observacoes

- O tempo de processamento depende do tamanho do video e da configuracao de frame_skip
- Menor frame_skip = analise mais precisa, porem processamento mais lento
- Recomendado: frame_skip=210 para analise a cada 7 segundos
- O DeepFace pode baixar pesos do modelo na primeira execucao (~100MB)
