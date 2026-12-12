import os, json, re, random
from openai import OpenAI
from sbu.paths import DATA

RECOMMENDED_SAMPLING_PARAMS = {
    "temperature": 0.6,
    "top_p": 0.9,
}
GPT_MODELS = ("gpt-4", "gpt-4o", "gpt-4o-mini")


class Agent:
    def __init__(self, instruction, role, examples=None, model_info='gpt-4o-mini'):
        self.instruction = instruction
        self.role = role
        self.model_info = model_info

        if self.model_info in GPT_MODELS:
            self.client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])
            self.messages = [
                {"role": "system", "content": instruction},
            ]
            if examples is not None:
                for example in examples:
                    self.messages.append({"role": "user", "content": example['question']})
                    self.messages.append({"role": "assistant", "content": example['answer'] + "\n\n" + example['reason']})
        elif self.model_info == 'vllm':

            self.client = OpenAI(
                api_key="EMPTY",
                base_url=os.environ["VLLM_BASE_URL"],
                timeout=3600.0
            )
            self.vllm_model_name = os.environ.get("VLLM_MODEL_NAME", "your-model-name")
            self.messages = [
                {"role": "system", "content": instruction},
            ]
            if examples is not None:
                for example in examples:
                    self.messages.append({"role": "user", "content": example['question']})
                    self.messages.append({"role": "assistant", "content": example['answer'] + "\n\n" + example['reason']})

    def chat(self, message):
        if self.model_info in GPT_MODELS:
            self.messages.append({"role": "user", "content": message})

            model_name = "gpt-4o-mini"

            response = self.client.chat.completions.create(
                model=model_name,
                messages=self.messages
            )

            self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
            return response.choices[0].message.content

        elif self.model_info == 'vllm':
            self.messages.append({"role": "user", "content": message})


            if len(self.messages) > 5:  # system + 2 turns (user + assistant) * 2
                system_msg = self.messages[0] if self.messages[0].get('role') == 'system' else None
                recent_messages = self.messages[-4:]
                if system_msg:
                    self.messages = [system_msg] + recent_messages
                else:
                    self.messages = recent_messages
                print(f"[Agent] Truncated message history to {len(self.messages)} messages")


            max_retries = 3
            for retry in range(max_retries):
                try:
                    response = self.client.chat.completions.create(
                        model=self.vllm_model_name,
                        messages=self.messages,
                        temperature=RECOMMENDED_SAMPLING_PARAMS["temperature"],
                        top_p=RECOMMENDED_SAMPLING_PARAMS["top_p"],
                    )

                    self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
                    return response.choices[0].message.content

                except Exception as e:
                    if "timeout" in str(e).lower() or "timed out" in str(e).lower():
                        if retry < max_retries - 1:
                            print(f"[WARNING] Request timeout on attempt {retry + 1}/{max_retries}, retrying...")
                            continue
                        else:
                            print(f"[ERROR] Request timeout after {max_retries} attempts, skipping this sample")

                            error_msg = f"[TIMEOUT_ERROR] Failed after {max_retries} attempts"
                            self.messages.append({"role": "assistant", "content": error_msg})
                            return error_msg
                    else:

                        raise

def setup_model(model_name):
    if model_name in GPT_MODELS:
        client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])
        return None, client
    elif model_name == 'vllm':

        client = OpenAI(
            api_key="EMPTY",
            base_url=os.environ["VLLM_BASE_URL"],
            timeout=3600.0
        )
        return None, client
    else:
        raise ValueError(f"Unsupported model: {model_name}")

def load_data(dataset, limit=None):
    test_qa = []
    examples = []

    test_path = os.environ.get("EVAL_FILE", DATA / dataset / "test.jsonl")
    train_path = os.environ.get("FEWSHOT_FILE", DATA / dataset / "train.jsonl")


    if not os.path.exists(test_path):
        test_path = train_path

    with open(test_path, 'r') as file:
        for i, line in enumerate(file):
            if limit and i >= limit:
                break
            test_qa.append(json.loads(line))

    if os.path.exists(train_path):
        with open(train_path, 'r') as file:
            for i, line in enumerate(file):
                if limit and i >= limit:
                    break
                examples.append(json.loads(line))

    return test_qa, examples

def create_question(sample, dataset):
    if dataset == 'medqa':
        question = sample['question'] + " Options: "
        options = []
        for k, v in sample['options'].items():
            options.append("({}) {}".format(k, v))
        random.shuffle(options)
        question += " ".join(options)
        return question, None
    elif dataset == 'medmcqa':

        opts = {
            'A': sample.get('opa', ''),
            'B': sample.get('opb', ''),
            'C': sample.get('opc', ''),
            'D': sample.get('opd', ''),
        }
        pairs = [f"({k}) {v}" for k, v in opts.items() if v is not None]
        random.shuffle(pairs)
        question = sample['question'] + " Options: " + " ".join(pairs)
        return question, None
    elif dataset == 'medreason':

        opts, _ = parse_options_and_label(sample, dataset)
        if opts:
            pairs = [f"({k}) {v}" for k, v in opts.items()]
            random.shuffle(pairs)
            question = sample['question'] + " Options: " + " ".join(pairs)
            return question, None
        else:
            return sample['question'], None
    return sample['question'], None

def _normalize_text(s: str) -> str:
    s = s or ''
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s

def parse_options_and_label(sample, dataset):


    if dataset == 'medqa':
        return sample.get('options', {}), sample.get('answer_idx')
    if dataset == 'medmcqa':
        opts = {
            'A': sample.get('opa', ''),
            'B': sample.get('opb', ''),
            'C': sample.get('opc', ''),
            'D': sample.get('opd', ''),
        }
        cop = sample.get('cop')
        label = 'ABCD'[cop] if isinstance(cop, int) and 0 <= cop < 4 else None
        return opts, label
    if dataset == 'medreason':

        raw = sample.get('options', '') or ''
        opts = {}
        for line in raw.splitlines():
            m = re.match(r"\s*([A-Z])[\.)]\s*(.*)$", line.strip())
            if m:
                key, text = m.group(1), m.group(2).strip()
                if key in 'ABCDE':
                    opts[key] = text

        ans = sample.get('answer', '') or ''

        ans_main = re.split(r"explanation\s*:", ans, flags=re.IGNORECASE)[0].strip()
        n_ans = _normalize_text(ans_main)
        label = None
        best = (0.0, None)
        for k, v in opts.items():
            n_opt = _normalize_text(v)
            if not n_opt:
                continue

            overlap = len(set(n_opt) & set(n_ans)) / max(1, len(set(n_opt)))
            if overlap > best[0]:
                best = (overlap, k)
            if n_opt and n_opt in n_ans:
                label = k
                break
        if label is None:
            label = best[1]
        return opts, label

    return {}, None
