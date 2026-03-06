# Sistema de Modelagem de Ameaças Baseado em IA (STRIDE)

Uma ferramenta automatizada de modelagem de ameaças que utiliza IA para analisar diagramas de arquitetura de software e gerar relatórios abrangentes de ameaças de segurança usando a metodologia STRIDE.

## Funcionalidades

- **Detecção Automática de Componentes**: Utiliza YOLOv8 para detectar componentes arquiteturais em imagens de diagramas
- **Análise de Ameaças STRIDE**: Mapeia componentes detectados para ameaças de segurança relevantes
- **Aprimoramento com LLM**: Integra com Google Gemini para descrições contextuais de ameaças
- **Relatórios Completos**: Gera relatórios detalhados em Markdown com ameaças e contramedidas
- **Interface CLI**: Ferramenta de linha de comando fácil de usar para integração em workflows

## Componentes Suportados

| Componente | Descrição |
|-----------|-------------|
| User | Usuários/atores humanos |
| Server | Servidores web/aplicação |
| Database | Bancos de dados SQL/NoSQL |
| API | Endpoints/gateways de API |
| Load Balancer | Balanceadores de carga |
| Firewall | Firewalls/WAF |
| Cloud Service | Serviços de nuvem genéricos |
| Storage | Armazenamento de arquivos/objetos |
| Cache | Redis/Memcached |
| Queue | Filas de mensagens |
| Container | Docker/Kubernetes |
| Lambda | Funções serverless |
| CDN | Redes de distribuição de conteúdo |

## Início Rápido

### Pré-requisitos

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recomendado) ou pip

### Instalação

```bash
# Clonar o repositório
git clone <repository-url>
cd threat-modeling-ai

# Instalar dependências com uv (não precisa criar venv manualmente)
uv sync

# Copiar template de ambiente
cp .env.example .env

# Configurar o modelo treinado
echo "MODEL_PATH=./models/yolov8_architecture.pt" >> .env

# Adicionar sua chave de API do Gemini ao .env (opcional, para aprimoramento com LLM)
echo "GEMINI_API_KEY=your_api_key_here" >> .env
```

### Uso Básico

```bash
# Analisar um diagrama de arquitetura
uv run python -m src.main analyze data/samples/diagram_1.png --no-llm

# Com opções
uv run python -m src.main analyze ./diagram.png -o ./reports -c 0.7 -v

# Sem LLM (modo offline)
uv run python -m src.main analyze ./diagram.png --no-llm

# Usando detecção mock (para testes sem modelo)
uv run python -m src.main analyze ./diagram.png --mock --no-llm
```

### Opções da CLI

```
Opções:
  --output, -o PATH       Diretório de saída para relatório (padrão: ./outputs)
  --confidence, -c FLOAT  Limite de confiança para detecção (padrão: 0.5)
  --model, -m PATH        Caminho para pesos do modelo customizado
  --verbose, -v           Habilitar saída detalhada
  --no-llm                Pular aprimoramento com LLM (usar apenas ameaças estáticas)
  --mock                  Usar detecção mock para testes
  --help                  Mostrar mensagem de ajuda
```

### Comandos Adicionais

```bash
# Mostrar informações do sistema e configuração
python -m src.main info

# Listar relatórios gerados
python -m src.main list-reports
```

## Configuração

Configure o sistema via variáveis de ambiente ou arquivo `.env`:

```bash
# Obrigatório (para aprimoramento com LLM)
GEMINI_API_KEY=sua_chave_api_gemini

# Opcional
MODEL_PATH=./models/yolov8_architecture.pt
CONFIDENCE_THRESHOLD=0.5
OUTPUT_DIR=./outputs
LOG_LEVEL=INFO
```

## Treinando Seu Próprio Modelo

### 1. Gerar Dataset com Ícones Reais

```bash
# Gera 1000 imagens com ícones AWS/Azure/GCP
uv run python scripts/generate_dataset_real_icons.py --train 700 --val 200 --test 100
```

### 2. Criar zip para upload

```bash
zip -r dataset_real.zip data/dataset_real/
```

### 3. Treinar no Google Colab (GPU)

1. Abra `training/train_colab.ipynb` no [Google Colab](https://colab.research.google.com/)
2. Faça upload do `dataset_real.zip`
3. Execute todas as células
4. Baixe o modelo treinado `best.pt`
5. Salve como `models/yolov8_architecture.pt`

## Estrutura do Projeto

```
threat-modeling-ai/
├── src/
│   ├── main.py              # Ponto de entrada da CLI
│   ├── detector/            # Detecção de componentes YOLOv8
│   ├── analyzer/            # Análise de ameaças STRIDE
│   ├── reporter/            # Geração de relatórios Markdown
│   └── knowledge/           # Bases de dados de ameaças/contramedidas
├── scripts/
│   ├── generate_dataset.py           # Gera dataset sintético
│   └── generate_dataset_real_icons.py # Gera dataset com ícones reais
├── training/
│   └── train_colab.ipynb    # Notebook para treinar no Colab
├── models/                  # Modelo treinado (.pt)
├── data/
│   ├── icons/organized/     # Ícones AWS/Azure/GCP organizados
│   ├── dataset_real/        # Dataset gerado (não versionado)
│   └── samples/             # Diagramas de exemplo
├── tests/                   # Testes unitários
├── outputs/                 # Relatórios gerados
├── pyproject.toml           # Configuração do projeto
├── uv.lock                  # Lock de dependências
└── README.md
```

## Metodologia STRIDE

STRIDE é uma metodologia de modelagem de ameaças desenvolvida pela Microsoft:

| Categoria | Propriedade de Segurança | Descrição |
|----------|-------------------|-------------|
| **S**poofing (Falsificação) | Autenticação | Personificar usuários ou sistemas |
| **T**ampering (Adulteração) | Integridade | Modificar dados ou código |
| **R**epudiation (Repúdio) | Não-repúdio | Negar ações realizadas |
| **I**nformation Disclosure (Divulgação de Informação) | Confidencialidade | Expor dados sensíveis |
| **D**enial of Service (Negação de Serviço) | Disponibilidade | Interromper serviço |
| **E**levation of Privilege (Elevação de Privilégio) | Autorização | Obter acesso não autorizado |

## Exemplo de Saída

```
╔═══════════════════════════════════════════════════════════╗
║      Sistema de Modelagem de Ameaças Baseado em IA        ║
║              FIAP PosTech Hackathon 2026                  ║
╚═══════════════════════════════════════════════════════════╝

Analisando: aws_architecture.png

Etapa 1/3: Detectando Componentes...
  6 componentes detectados

Componentes Detectados:
  - Load Balancer (92.0%)
  - Server (89.0%)
  - Server (91.0%)
  - Database (94.0%)
  - API Gateway (85.0%)
  - Storage (88.0%)

Etapa 2/3: Analisando Ameaças (STRIDE)...
  Aprimoramento LLM habilitado
  32 ameaças identificadas
  Ameaças críticas: 5
  Ameaças de alto risco: 12

Etapa 3/3: Gerando Relatório...

==================================================
Análise Concluída!
==================================================

Relatório salvo em: ./outputs/threat_report_20250302_143022.md
```

## Desenvolvimento

### Executando Testes

```bash
# Executar todos os testes
uv run pytest

# Executar com cobertura
uv run pytest --cov=src --cov-report=html

# Executar arquivo de teste específico
uv run pytest tests/test_analyzer.py -v
```

### Qualidade de Código

```bash
# Linting
uv run ruff check src/ tests/

# Verificação de tipos
uv run mypy src/

# Formatar código
uv run ruff format src/ tests/
```

## Integração via API

O sistema pode ser estendido para uso via API:

```python
from src.detector import YOLODetector
from src.analyzer import ThreatAnalyzer, GeminiClient
from src.reporter import MarkdownReporter

# Inicializar componentes
detector = YOLODetector(confidence_threshold=0.5)
gemini_client = GeminiClient()
analyzer = ThreatAnalyzer(gemini_client=gemini_client)
reporter = MarkdownReporter(output_dir="./reports")

# Executar análise
detection_result = detector.detect("architecture.png")
analysis_result = analyzer.analyze(detection_result)
report_path = reporter.generate_report(detection_result, analysis_result)
```

## Contribuindo

1. Faça um fork do repositório
2. Crie uma branch de feature (`git checkout -b feature/funcionalidade-incrivel`)
3. Commit suas alterações (`git commit -m 'Adiciona funcionalidade incrível'`)
4. Push para a branch (`git push origin feature/funcionalidade-incrivel`)
5. Abra um Pull Request

## Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo LICENSE para detalhes.

## Agradecimentos

- [Ultralytics YOLOv8](https://docs.ultralytics.com/) - Framework de detecção de objetos
- [Google Generative AI](https://ai.google.dev/) - API LLM Gemini
- [Microsoft STRIDE](https://docs.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats) - Metodologia de modelagem de ameaças
- [Ícones Azure](https://learn.microsoft.com/pt-br/azure/architecture/icons/)
- [Ícones AWS](https://aws.amazon.com/pt/architecture/icons/)
- [Ícones Google](https://cloud.google.com/icons)


---

*Desenvolvido para o Hackathon FIAP PosTech 2026*
