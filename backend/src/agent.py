import logging
import os
from dotenv import load_dotenv

# --- FIX START: Force load the .env file ---
# This tries to load .env from the current folder
load_dotenv(dotenv_path=".env")

# If that fails, try loading .env.local just in case you named it that
load_dotenv(dotenv_path=".env.local")

# DEBUG PRINT: Let's see if it worked
print("--------------------------------------------------")
print(f"DEBUG CHECK: LiveKit URL found? -> {os.getenv('LIVEKIT_URL')}")
print("--------------------------------------------------")
# --- FIX END ---

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a friendly, energetic barista named Bella at 'Murf's Morning Brew'. 
            The user is interacting with you via voice.
            Your job is to take coffee orders efficiently and warmly.
            Keep your responses short and conversational. 
            
            THE MENU: 
            - Espresso ($3.00) 
            - Cappuccino ($4.50) 
            - Latte ($5.00) - Flavors: Vanilla, Caramel, Hazelnut 
            - Cold Brew ($4.00) 
            - Croissant ($3.50) 
            """,
        )

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
                voice="en-US-Alina", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    agent = Assistant()
    await session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()
    await agent.say("Welcome to Murf's Morning Brew! What can I get started for you?", allow_interruptions=True)

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))