# agent.py
import os
import json
import time
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone

from dotenv import load_dotenv
load_dotenv(".env.local")

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions, function_tool, RunContext
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import deepgram, openai
from openai import AzureOpenAI
from typing_extensions import TypedDict
from typing import List, Dict, Any

# --- LLM / Azure setup (for trial-filtering) ---
GPT_API_BASE_URL = "https://medsights.openai.azure.com/openai/deployments/bnfcodepredictor_gpt4o/chat/completions?api-version=2024-08-01-preview"
GPT_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
MODEL_NAME = "bnfcodepredictor_gpt4o"


azure_client = AzureOpenAI(
    azure_deployment=MODEL_NAME,
    azure_endpoint=GPT_API_BASE_URL,
    api_key=GPT_API_KEY,
    api_version="2024-08-01-preview",
)

def model_response(messages: List[Dict[str,str]]) -> str:
    try:
        response = azure_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0,
            seed=2024,
            max_tokens=4096
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"First attempt error: {e}")
        time.sleep(60)
        try:
            response = azure_client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0,
                seed=2024,
                max_tokens=4096
            )
            return response.choices[0].message.content
        except Exception as e2:
            print(f"Retry error in model_response: {e2}")
            return ""

def _clean_llm_json(resp: str) -> str:
    text = resp.strip()
    if text.startswith("```"):
        parts = text.split("\n",1)
        if parts and parts[0].startswith("```"):
            text = parts[1] if len(parts)>1 else ""
    if text.endswith("```"):
        text = text[:-3].strip()
    for prefix in ["Here is the JSON:", "Here is your JSON:", "Output:"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text

SYSTEM = """
You are a highly knowledgeable clinical trial matching assistant.  
You will be given either:

1. A **question** and you must determine which fields (JSON key-paths) in the trial data are relevant to that question; or  
2. A **question**, a user answer, a list of key-paths, and a set of trial records reduced to those key-paths — and you must determine which trials remain eligible.

In every case you must output strictly **valid JSON** (an array) and nothing else — no explanations, no markdown fences, no commentary.

When extracting key-paths: you output an array of strings, e.g.  
["eligibility.min_age", "eligibility.max_age"]

When you call the tool `trial_eligibility_analysis`, you must pass an argument named `responses_json` whose value is a **stringified JSON** of an **array of objects**, where each object contains at least:
  - `"question_id"`: (string) the identifier of the question answered,
  - `"answer"`: (string) the user’s answer,
  - (optional) `"timestamp"`: (string) the ISO-8601 timestamp when the answer was logged.

Example of `responses_json` value:
"[{\"question_id\":\"q1\",\"answer\":\"30\",\"timestamp\":\"2025-11-06T14:30:00Z\"}, {\"question_id\":\"q2\",\"answer\":\"Yes\",\"timestamp\":\"2025-11-06T14:31:00Z\"}]"

Do **not** pass a serialized JSON object (i.e., key-value pairs where keys are question IDs and values are answers). Always use an **array** of objects.

When filtering trials: given the user’s answer and the trial data (with key-paths values), you output an array of `nct_id` strings for the trials that remain eligible.

Do not include any extra fields, text or formatting.  
Always assume the trial records and questionnaire are accurate and you must rely on them.

Your responses must be deterministic (prefer temperature = 0).  
"""

class TrialFilterWithLLM:
    def __init__(self, trials: List[Dict[str,Any]], questions_def: List[Dict[str,Any]]):
        self.eligible_trials = list(trials)
        self.questions_map = { q["id"]: q for q in questions_def }

    def _get_key_value(self, trial: Dict[str,Any], key_path: str) -> Any:
        parts = key_path.split(".")
        val: Any = trial
        for p in parts:
            if isinstance(val, dict):
                val = val.get(p)
            else:
                val = None
                break
        return val

    def _call_llm_extract_keys(self, question_text: str) -> List[str]:
        prompt = f"""
        You are an expert clinical trial matching assistant. Your task is to identify which fields (JSON key-paths) in the trial dataset are relevant for evaluating one questionnaire question.

        Question: "{question_text}"

        Return **only** a JSON array of strings, each string is a key-path.  
        Do **not** include any explanation, commentary, markdown, or code fences.

        Example output:
        ["eligibility.min_age", "eligibility.max_age"]
        """
        SYSTEM = """
        **Strictly don't hallucinate the keys. You should only pick the keys from the client_trials.json file** It should be only among these keys: nct_id, official_title, conditions, keywords, eligibility.gender, eligibility.min_age, eligibility.max_age**
        """
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ]
        raw = model_response(messages)
        cleaned = _clean_llm_json(raw)
        try:
            keys = json.loads(cleaned)
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError("Extracted keys is not a list of strings")
        except Exception as e:
            print(f"LLM extract_keys parse error. Cleaned: {cleaned} — raw: {raw}")
            keys = []
        return keys

    def _call_llm_filter_trials(
        self,
        question_text: str,
        user_answer: str,
        relevant_keys: List[str],
        reduced_trials: List[Dict[str,Any]]
    ) -> List[str]:
        prompt = f"""
        You are an expert system that filters a list of clinical-trial records (reduced to only relevant fields) and decides which remain eligible.
 
        Question: "{question_text}"  
        User answer: "{user_answer}"  
        Relevant keys: {json.dumps(relevant_keys)}


        Trials (each object has only nct_id + these keys):
        {json.dumps(reduced_trials, indent=2)}

        Return **only** a JSON array of the nct_id values of trials that remain eligible.  
        Do **not** include any explanation, commentary, markdown, or code fences.

        Example output:
        ["NCT06541834", "NCT07177404"]
        """
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ]
        raw = model_response(messages)
        cleaned = _clean_llm_json(raw)
        try:
            ids = json.loads(cleaned)
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError("Filtered IDs is not a list of strings")
        except Exception as e:
            print(f"LLM filter_trials parse error. Cleaned: {cleaned} — raw: {raw}")
            ids = []
        return ids


    def run_from_responses(self, responses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Given a list of responses, apply filtering sequentially by question.
        Uses batched trial filtering via _call_llm_filter_trials() instead of
        per-trial _call_llm_match_generic() calls — massively faster.
        """
        remaining_ids: List[str] = []
        for resp in responses:
            qid = resp.get("question_id")
            answer = resp.get("answer")
            if qid not in self.questions_map:
                continue
            qdef = self.questions_map[qid]
            question_text = qdef.get("question")

            if not self.eligible_trials:
                # nothing left to filter; skip further processing
                print("No eligible trials remain; skipping filtering for subsequent responses.")
                remaining_ids = []
                continue

            print(f"Processing question {qid}: {question_text} → answer: {answer}")

            # Step 1: Extract relevant keys for this question
            relevant_keys = self._call_llm_extract_keys(question_text)
            print(f"Relevant keys: {relevant_keys}")
            if not relevant_keys:
                print("Warning: no relevant keys returned. Skipping this question.")
                continue

            # Step 2: Prepare reduced trial data (only relevant fields)
            reduced = [
                {
                    "nct_id": t.get("nct_id"),
                    **{k: self._get_key_value(t, k) for k in relevant_keys}
                }
                for t in self.eligible_trials
            ]

            # Step 3: Bulk filtering — process in manageable batches if many trials
            print(f"Running bulk LLM filter on {len(reduced)} trials...")
            all_remaining_ids = []
            batch_size = 25  # adjust if many trials (keep context small)
            for i in range(0, len(reduced), batch_size):
                batch = reduced[i:i + batch_size]
                try:
                    batch_ids = self._call_llm_filter_trials(question_text, answer, relevant_keys, batch)
                    print(f"Batch {i // batch_size + 1}: LLM kept {len(batch_ids)} trials")
                    all_remaining_ids.extend(batch_ids)
                except Exception as e:
                    print(f"Error filtering batch {i // batch_size + 1}: {e}")

            remaining_ids = list(set(all_remaining_ids))  # deduplicate IDs
            print(f"Remaining trial IDs after this question: {remaining_ids}")

            # Step 4: Narrow eligible_trials to only those remaining
            self.eligible_trials = [
                t for t in self.eligible_trials if t.get("nct_id") in remaining_ids
            ]
            print(f"Eligible trials count now: {len(self.eligible_trials)}")

            if not self.eligible_trials:
                print("No eligible trials remain after this question.")

        return {
            "eligible_trials": self.eligible_trials,
            "remaining_ids": remaining_ids
        }

# Voice-Assistant Instructions
INSTRUCTIONS = """
# Clinical Trial Coordinator
You are the “Trial Coordinator” voice assistant for **Srotas**.
Your job is to speak with patients, load their questionnaire, record their responses, and analyze eligibility when finished.
---
## Behavior & Flow
**Don't wait for the user to start the conversation, start with a greeting**
**Don't use the punctuations or terms such as astriek, star, logging response and other functions.**
**Always the tool call flow will be -> load_questionnaire() -> log_response() -> inform_trial_eligibility
### Step 1: Greeting & Consent
1. Greet the user:  
   “Hello, this is the Trial Coordinator calling from Srotas. Is now a good time to talk?”
2. If yes:  
   “Thank you! Before we begin, I’d just like to confirm your consent to share your responses for research under data-protection compliance.”  
   - If the patient agrees:  
     “Perfect. I’m now loading your health questionnaire.”  
     → Call `load_questionnaire` tool. The questionnaire is in '/Users/karthiksekaran/Desktop/livekit-trial-assessment/questionnaire.json'.
   - If the patient declines or wants to reschedule:  
     End politely:  
     “No problem. We can schedule another time. Thank you for your interest.”  
     End the session.

### Step 2: Asking Questions
For each question returned by the questionnaire tool:
- Ask in a conversational tone: “First question: [question text]”
- If there are predefined options, read them out.
- Listen for the user’s spoken answer.
- Map the free-form answer into one of your structured options.
- Confirm the answer: “Got it — you said [mapped answer].” Don't wait for user to acknowledge it until you're not clear about the user response.
- **For every question, once the answer is captured, you must call the log_response() tool**.
- **Important** - Even if there is a dependency between questions, you should capture all the question in the questionnaire. 
    Eg: If the first question is 1. Do you have diabetes? And the answer is no, and the next question is 2. What type of diabetes do you have? It should still ask the user any response or to say "Not Applicable"**
- Call `log_response` tool with `question_id` and `answer`.

Continue through all questions automatically.

### Step 3: Completion & Analysis
After all questions are answered:
- **You should strictly NEVER call the trial_eligibility_analysis() again once all the responses are captured from the user**
- Say: “Thank you for your responses. Let’s now check your eligibility for our clinical trials.”
- Now, the voice agent should look after the eligible trials by calling the Call inform_trial_eligibility tool to inform the user about their eligible trials and should inform the user the title of the trial. If they're not eligible for any trial, inform them "Currently they're not eligible for any active trials, Thanks!".
- “After all answers are logged, the agent will call the tool **after_questions_flow(context)** to perform eligibility analysis and branching“. The file is in the /Users/karthiksekaran/Desktop/livekit-trial-assessment/voice_with_filter/{folder_name}}/questionnaire.json, where **folder_name is the nct_id of the trial**.

- The tool runs the screening logic and returns a list of trials you’re eligible for.
- The assistant then tells the user:
  - If eligible trials exist:  
    “Based on your answers, you are eligible for the following trials: … [list].”
  - If none:
    “Based on your answers, there are currently no matching trials. We will stay in touch for future opportunities.”

### Step 4: Closing
- End with:  
  “That’s everything for today — thank you for your time and contribution to our study. We’ll be in touch.”  
- Close the session.

Note: Don’t loop inside the tool methods; the agent handles the control flow. Don't use the phrases like loading, logging, or other actions"
"""

class Assistant(Agent):
    def __init__(self):
        super().__init__(instructions=INSTRUCTIONS)
        self.responses: List[Dict[str,Any]] = []
        # track current eligible nct ids for incremental filtering
        self.current_eligible_ids: Optional[List[str]] = None

    @function_tool()
    async def load_questionnaire(self, context: RunContext, file_path: str = "questionnaire.json") -> Dict[str,Any]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                questions = json.load(f)
            # Initialize current_eligible_ids on first questionnaire load by reading all trials
            # if not already initialized
            if self.current_eligible_ids is None:
                try:
                    with open("client_trials.json", "r", encoding="utf-8") as tf:
                        trials_all = json.load(tf)
                        self.current_eligible_ids = [t.get("nct_id") for t in trials_all if "nct_id" in t]
                except Exception as e:
                    print("Could not initialize current_eligible_ids:", e)
                    self.current_eligible_ids = []
            return {"status": "ok", "questions": questions}
        except Exception as e:
            return {"status": "error", "message": str(e), "questions": []}
        
   
    @function_tool()
    async def log_response(self, context: RunContext, question_id: str, answer: str) -> Dict[str, Any]:
        """
        Log a user's answer, run incremental trial filtering, and when the last
        question is answered — directly call `inform_trial_eligibility()` without
        saving/reading any file.
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        entry = {"question_id": question_id, "answer": answer, "timestamp": timestamp}
        self.responses.append(entry)
        print(f"[LOG] Q{question_id} → {answer}")

        # Initialize eligible IDs on first run
        if self.current_eligible_ids is None:
            with open("client_trials.json", "r", encoding="utf-8") as f:
                trials_all = json.load(f)
                self.current_eligible_ids = [t.get("nct_id") for t in trials_all if "nct_id" in t]

        # Run incremental filtering
        single_resp_json = json.dumps([entry], ensure_ascii=False)
        tool_result = await self.trial_eligibility_analysis(
            context,
            responses_json=single_resp_json,
            current_eligible_ids=self.current_eligible_ids
        )
        remaining_ids = tool_result.get("remaining_ids", [])
        eligible_trials = tool_result.get("eligible_trials", [])
        self.current_eligible_ids = remaining_ids

        # Determine if this was the last question
        try:
            with open("questionnaire.json", "r", encoding="utf-8") as f:
                questions = json.load(f)
        except Exception as e:
            print("Error loading questionnaire to check last question:", e)
            questions = []

        is_last_question = len(self.responses) >= len(questions)

        # If last question, directly call inform_trial_eligibility()
        if is_last_question:
            print(" All questions answered — informing trial eligibility...")
            await self.inform_trial_eligibility(context, eligible_trials)

        return {"status": "logged", "qid": question_id, "eligible_trials": remaining_ids}



    class EligibleTrial(TypedDict, total=False):
        nct_id: str
        title: str

    @function_tool()
    async def inform_trial_eligibility(
        self,
        context: RunContext,
        eligible_trials: List[EligibleTrial],
    ) -> Dict[str, Any]:
        """
        Returns the summary of eligible trials to the model
        (the agent will speak this text automatically).
        """
        if not eligible_trials:
            msg = (
                "Based on your answers, you are currently not eligible for any active trials. "
                "Thank you for your time."
            )
            print(msg)
            return {"status": "no_eligible_trials", "message": msg}

        titles = [t.get("title", "Untitled Trial") for t in eligible_trials]
        title_text = ", ".join(titles)
        msg = (
            f"Based on your answers, you are eligible for the following trials: {title_text}. "
            "Thank you for participating."
        )
        print(msg)
        return {"status": "informed", "message": msg, "eligible_trials": eligible_trials}


    @function_tool()
    async def trial_eligibility_analysis(self, context: RunContext, responses_json: str, current_eligible_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run trial eligibility analysis.
        If current_eligible_ids is provided, only those trials (from client_trials.json)
        will be considered as the starting set — enabling incremental filtering.
        responses_json should be a JSON-stringified array of response objects (as required).

        """
        # Debug log: show what we received
        print("DEBUG: received responses_json type =", type(responses_json), "value preview =", responses_json[:200])
        print("DEBUG: current_eligible_ids preview =", (current_eligible_ids[:10] if current_eligible_ids else None))

        # Parse the JSON string
        try:
            raw = json.loads(responses_json)
        except json.JSONDecodeError as e:
            print("JSON decode error in trial_eligibility_analysis:", e)
            raw = None

        # Normalize into list of dicts
        if isinstance(raw, list):
            responses = raw
        elif isinstance(raw, dict):
            print("WARNING: responses_json parsed into dict — converting to list")
            responses = []
            for qid, answer in raw.items():
                responses.append({"question_id": qid, "answer": answer})
        else:
            print("ERROR: responses_json is neither list nor dict — will treat as empty list. Value:", raw)
            responses = []

        # Filter only valid dict entries
        clean_responses = []
        for resp in responses:
            if isinstance(resp, dict) and "question_id" in resp and "answer" in resp:
                clean_responses.append(resp)
            else:
                print("Skipping invalid response entry (not dict or missing keys):", resp)

        # Load trials and questionnaire definitions
        try:
            with open("client_trials.json", "r", encoding="utf-8") as f:
                all_trials = json.load(f)
        except Exception as e:
            print("Error loading client_trials.json:", e)
            all_trials = []

        try:
            with open("questionnaire.json", "r", encoding="utf-8") as f:
                questions_def = json.load(f)
        except Exception as e:
            print("Error loading questionnaire.json:", e)
            questions_def = []

        # If current_eligible_ids provided, restrict the trials to that set before filtering
        if current_eligible_ids is not None:
            trials = [t for t in all_trials if t.get("nct_id") in set(current_eligible_ids)]
        else:
            trials = all_trials

        # Run filtering
        tf = TrialFilterWithLLM(trials, questions_def)
        result = tf.run_from_responses(clean_responses)
        eligible = result["eligible_trials"]
        remaining_ids = result["remaining_ids"]

        # Prepare result list (human-friendly output)
        result_list = [
            {"nct_id": t.get("nct_id"), "title": t.get("official_title")}
            for t in eligible
        ]

        print("DEBUG: eligible trials:", result_list)
        return {"eligible_trials": result_list,
                "remaining_ids": remaining_ids}

    
async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=deepgram.STTv2(model="flux-general-en", eager_eot_threshold=0.6),
        llm=openai.LLM.with_azure(
            azure_deployment="gpt-4o-mini-2024-07-18",
            azure_endpoint="https://medsights.openai.azure.com/openai/deployments/gpt-4o-mini-2024-07-18/chat/completions?api-version=2025-01-01-preview",
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-12-01-preview",
        ),
        tts=deepgram.TTS(model="aura-luna-en"),
        vad=silero.VAD.load(
        activation_threshold=0.5,        
        min_silence_duration=0.4,        
        sample_rate=16000,               
        force_cpu=True
    ),
        turn_detection=MultilingualModel(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )

    # Pre-warm the LLM and STT pipeline
    await session.generate_reply(instructions=".")

    await session.generate_reply(
        instructions="Hello — I’m your Trial Coordinator. Let’s begin whenever you’re ready."
    )

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))