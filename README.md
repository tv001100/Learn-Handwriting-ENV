# Learn Handwriting: AI-Powered Letter Drawing Environment

## Project Overview

This innovative OpenEnv environment replicates the precision of industrial CNC machines and robotic plotters, where an AI agent must master the art of drawing alphabetic characters through strategic stroke planning. By issuing precise coordinate commands, the agent transforms blank canvases into recognizable letters, fulfilling the hackathon's mandate for real-world task simulation beyond mere entertainment.

The platform creates a sophisticated reinforcement learning challenge, compelling agents to break down intricate letterforms into optimal stroke patterns, optimizing both fidelity and efficiency in their artistic execution.

**Space URL** - https://huggingface.co/spaces/tvjiya/Learn-Handwriting-ENV

## Architecture

The project follows the OpenEnv 5-step implementation pattern:

### Components

1. **Models (`models.py`)**: Type-safe definitions for actions, observations, and state metadata
   - `LearnHandwritingAction`: Represents stroke commands with coordinates and width
   - `LearnHandwritingObservation`: Contains feedback, reward, and progress metrics
   - `LearnHandwritingState`: Tracks episode metadata and step count

2. **Environment Logic (`server/learn_handwriting_environment.py`)**: Core simulation logic
   - Loads target character images from the `characters/` directory
   - Implements `reset()`, `step()`, and `state()` methods
   - Uses Bresenham line drawing algorithm for stroke rendering
   - Computes pixel-level intersection over union (IoU) for evaluation

3. **Client (`client.py`)**: HTTP client for interacting with the environment
   - `HTTPEnvClient` class for making API calls
   - Handles serialization/deserialization of actions and observations

4. **Server (`server/app.py`)**: FastAPI-based HTTP server
   - Exposes REST endpoints: `/reset`, `/step`, `/state`, `/schema`
   - WebSocket endpoint `/ws` for persistent sessions
   - Built using OpenEnv's `create_fastapi_app()` utility

5. **Inference (`inference.py`)**: LLM integration script
   - Uses OpenAI client with environment variables
   - Implements structured logging for evaluation
   - Regex-parsed command extraction for efficiency

6. **Docker (`server/Dockerfile`)**: Containerization for deployment
   - Packages the application for automated validation
   - Ensures consistent runtime environment

### Data Flow

```
Agent (LLM) → Inference Script → HTTP Client → Server API → Environment → Reward Calculation → Observation → Agent
```

## Tasks and Grading System

The environment implements three difficulty levels, each with specific character sets and evaluation criteria:

### Task Levels

- **Easy**: Straight-line letters (`L`, `V`)
  - Requires 2-3 strokes for optimal completion
  - Focuses on basic line drawing capabilities

- **Medium**: Diagonal and multi-segment letters (`B`, `A`)
  - Requires 3-5 strokes
  - Introduces geometric complexity with angles

- **Hard**: Curved letters (`C`, `S`)
  - Requires 5-8 strokes
  - Challenges agents with arc approximation

### Automated Grading

The final grader produces scores between 0.0 and 1.0 using Intersection over Union (IoU):

```
IoU = (Correct Pixels ∩ Target Pixels) / (Correct Pixels ∪ Target Pixels)
```

Where:
- Correct Pixels: Pixels drawn by agent that overlap target
- Target Pixels: Ground truth character pixels
- Score clamped to [0.0, 1.0] range

Alternative clamped formula: `max(0.0, (correct - incorrect) / total_pixels)`

## Reward System

The environment provides dense reward signals for learning:

### Step Reward Formula

```
reward = (correct_pixels - incorrect_pixels) / total_target_pixels
```

Where:
- `correct_pixels`: Pixels drawn that overlap the target character
- `incorrect_pixels`: Pixels drawn outside the target (background penalty)
- `total_target_pixels`: Total pixels in the ground truth character

### Reward Properties

- **Positive Rewards**: Awarded for accurate stroke placement
- **Negative Rewards**: Penalize drawing on background areas
- **Partial Credit**: Rewards scale with overlap quality
- **Termination**: Episode ends when 90% target coverage achieved or 15 strokes used

### Episode Dynamics

- Maximum 15 strokes per episode
- Success threshold: 90% target pixel coverage
- Early termination on success or failure
- Progress tracking via `match_percentage` in observations

## Installation

### Prerequisites

- Python 3.8+
- pip or uv package manager
- Docker (for containerized deployment)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/tv001100/Learn-Handwriting-ENV.git
cd learn-handwriting-env
```

2. Install dependencies:
```bash
# Using pip
pip install -r server/requirements.txt

# Or using uv (recommended)
uv sync
```

3. Verify character images are present:
```bash
ls learnhandwriting/characters/
```

## How to Run

### Development Server

Start the FastAPI server with auto-reload:

```bash
# Using uvicorn directly
uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

# Or using uv
uv run uvicorn server.app:app --reload --host 0.0.0.0 --port 8000
```

### Production Server

For production deployment:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4
```

### API Endpoints

- `POST /reset`: Reset environment and get initial observation
- `POST /step`: Execute an action and get next observation
- `GET /state`: Get current environment state
- `GET /schema`: Get action/observation type schemas
- `WS /ws`: WebSocket endpoint for persistent sessions

### Running Inference

Execute the LLM inference script:

```bash
python inference.py
```

Required environment variables:
- `API_BASE_URL`: OpenAI API base URL
- `MODEL_NAME`: Model identifier
- `HF_TOKEN`: Hugging Face token

### Docker Deployment

Build and run the container:

```bash
cd learnhandwriting
docker build -f server/Dockerfile -t learn-handwriting-env .
docker run -p 8000:8000 learn-handwriting-env
```

## Configuration

### Environment Configuration (`openenv.yaml`)

```yaml
spec_version: 1
name: learn_handwriting
type: space
runtime: fastapi
app: server.app:app
port: 8000
```

### Task Selection

Modify the environment initialization to change difficulty:

```python
env = LearnHandwritingEnvironment(task="easy")   # "easy", "medium", or "hard"
```

## Usage Examples

### Basic Interaction

```python
from client import HTTPEnvClient
from models import LearnHandwritingAction

client = HTTPEnvClient("http://localhost:8000")

# Reset environment
obs = client.reset()
print(f"Target: {obs.target_character}")

# Execute stroke
action = LearnHandwritingAction(x1=10, y1=10, x2=90, y2=90, width=3)
obs = client.step(action)
print(f"Reward: {obs.reward}, Match: {obs.match_percentage:.2%}")
```

### LLM Integration

The inference script demonstrates complete agent interaction:

```python
# System prompt instructs LLM to output regex-parsable commands
system_prompt = """
Draw the target character using stroke commands in format:
[PLOT: x1,y1,x2,y2,width]
Only output the command, no other text.
"""

# Parse LLM response with regex
match = re.search(r'\[PLOT:\s*(\d+),(\d+),(\d+),(\d+),(\d+)\]', response)
if match:
    x1, y1, x2, y2, width = map(int, match.groups())
    action = LearnHandwritingAction(x1=x1, y1=y1, x2=x2, y2=y2, width=width)
```

## Logging and Evaluation

The inference script must emit structured logs:

```
[START] Task started
[STEP] Step 1: reward=0.15, match=15.2%
[STEP] Step 2: reward=0.08, match=23.1%
...
[END] Final score: 0.87
```

Any deviation from this format results in evaluation failure.

## Deployment

### Hugging Face Spaces

1. Create a new Space with Docker runtime
2. Upload the project files
3. Ensure `openenv.yaml` is in the root
4. The Space will automatically build and deploy

### Local Docker

```bash
docker build -t learn-handwriting-env .
docker run -p 8000:8000 learn-handwriting-env
```

## Author
Jiya 
