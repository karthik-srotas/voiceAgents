# Steps:

1. git clone https://github.com/karthik-srotas/voiceAgents.git

2. cd voiceAgents

3. uv init 

4. Add the following packages to your environment

   ```
    uv add \
    "livekit-agents[openai]~=1.2" \
    "livekit-plugins-noise-cancellation~=0.2" \
    "python-dotenv"
    uv add "livekit-agents[turn-detector]~=1.2"
    uv add "livekit-agents[silero]~=1.2"
    uv run agent.py download-files
    uv add "livekit-agents[deepgram]~=1.2"
    ```

6. uv run agent.py download-files

7. uv run agent.py console   

# Environment Variable Requirements:

```
LIVEKIT_URL=
LIVEKIT_API_KEY=
LIVEKIT_API_SECRET=

NEXT_PUBLIC_LIVEKIT_URL=
DEEPGRAM_API_KEY=
AZURE_OPENAI_API_KEY=
```
