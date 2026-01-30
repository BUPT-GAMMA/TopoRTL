# coding=utf-8
import json, time, re, os
from tqdm import tqdm
from utils import call_llm_client, get_prompt, count_tokens, get_max_tokens_for_model
from google.genai import types
from openai import OpenAI


# from rename file
def normalize_name(name):
    """
    Normalizes a variable name:
    1. If starts with '\', removes it for processing (but it's part of the original name).
    2. Replaces non-alphanumeric (excluding '_') characters with '_'.
    """
    processed_name = name
    if processed_name.startswith('\\'):
        processed_name = processed_name[1:]
    # Replace non-alphanumeric (excluding '_') with '_'
    processed_name = re.sub(r'[^a-zA-Z0-9_]', '_', processed_name)
    # Collapse multiple underscores
    processed_name = re.sub(r'_+', '_', processed_name)
    # # Remove leading/trailing underscores that might result
    # processed_name = processed_name.strip('_')

    # check grammar
    assert processed_name != ''
    assert not processed_name[0].isdigit()
    assert processed_name[0] != '$'

    return processed_name


def pattern_to_condition(pattern, signal_name):
    desc = []
    bin_part = pattern.split("'b")[1]
    for idx, bit in enumerate(reversed(bin_part)):
        if bit in ('0', '1'):
            desc.append(f"{signal_name}[{idx}] is {bit}")
    if not desc:
        return "always"
    return " and ".join(desc)


def des_function(func_lines):
    # 1. Parse the header to get function name and output width
    header = func_lines[0]
    width_match = re.search(r'^function\s+\[(\d+):(\d+)\]\s+(.*);', header)
    if width_match:
        msb, lsb, name = width_match.groups()
        out_width = abs(int(msb) - int(lsb)) + 1
    else:
        name = "unknown"
        out_width = None
        raise ValueError

    # 2. Parse inputs
    inputs = []
    case_start = 1
    for line in func_lines[1:]:
        m = re.match(r'^input\s+\[(\d+):(\d+)\]\s*(.*);', line)
        if m:
            imsb, ilsb, var = m.groups()
            width = abs(int(imsb) - int(ilsb)) + 1
            inputs.append((var, width))
            case_start += 1
        elif re.match(r'^casez', line):
            break

    cases = ''
    conditions = []
    operations = []
    after_cond = False
    for line in func_lines[case_start:]:
        if re.match(r'^casez', line):
            cases = re.findall(r"^casez\s+\((.*)\)(.*)", line)[0][0]
        elif re.match(r"(\d+'b[01?]+):", line) or re.match(r"^default:", line):
            if re.match(r"(\d+'b[01?]+):", line):
                cond_pattern = re.findall(r"(\d+'b[01?]+):", line)[0]
                conditions.append(pattern_to_condition(cond_pattern, cases))
            else:
                conditions.append('default')
            after_cond = True
        elif after_cond:
            operation = re.findall(r"(.*)\s+=\s+(.*);", line)[0][-1]
            operations.append(operation)
            after_cond = False
        elif re.match(r'^endcase', line):
            break

    parts = []
    if name and out_width:
        parts.append(f"Function '{name}' outputs {out_width} bits")
    elif name:
        parts.append(f"Function '{name}'")

    if inputs:
        inp_desc = ", ".join([f"{var} ({width} bits)" for var, width in inputs])
        parts.append(f"takes inputs: {inp_desc}")

    for cond_desc, expr in zip(conditions, operations):
        if cond_desc == 'default':
            parts.append(f"otherwise returns {expr}")
        else:
            parts.append(f"when {cond_desc}, returns {expr}")

    return "; ".join(parts) + "."


def des_function_shorter(func_lines):
    # 1. Parse the header to get function name and output width
    header = func_lines[0]
    width_match = re.search(r'^function\s+\[(\d+):(\d+)\]\s+(.*);', header)
    if width_match:
        msb, lsb, name = width_match.groups()
        out_width = abs(int(msb) - int(lsb)) + 1
    else:
        name = "unknown"
        out_width = None
        raise ValueError

    # 2. Parse inputs
    inputs = []
    case_start = 1
    for line in func_lines[1:]:
        m = re.match(r'^input\s+\[(\d+):(\d+)\]\s*(.*);', line)
        if m:
            imsb, ilsb, var = m.groups()
            width = abs(int(imsb) - int(ilsb)) + 1
            inputs.append((var, width))
            case_start += 1
        elif re.match(r'^casez', line):
            break

    cases = ''
    conditions = []
    operations = []
    after_cond = False
    for line in func_lines[case_start:]:
        if re.match(r'^casez', line):
            cases = re.findall(r"^casez\s+\((.*)\)(.*)", line)[0][0]
        elif re.match(r"(\d+'b[01?]+):", line) or re.match(r"^default:", line):
            if re.match(r"(\d+'b[01?]+):", line):
                cond_pattern = re.findall(r"(\d+'b[01?]+):", line)[0]
                conditions.append(pattern_to_condition(cond_pattern, cases))
            else:
                conditions.append('default')
            after_cond = True
        elif after_cond:
            operation = re.findall(r"(.*)\s+=\s+(.*);", line)[0][-1]
            operations.append(operation)
            after_cond = False
        elif re.match(r'^endcase', line):
            break

    parts = []
    if name and out_width:
        parts.append(f"Function '{name}' outputs {out_width} bits")
    elif name:
        parts.append(f"Function '{name}'")

    if inputs:
        inp_desc = ", ".join([f"{var} ({width} bits)" for var, width in inputs])
        parts.append(f"takes inputs: {inp_desc}")

    if len(conditions) <= 10:
        for cond_desc, expr in zip(conditions, operations):
            if cond_desc == 'default':
                parts.append(f"otherwise returns {expr}")
            else:
                parts.append(f"when {cond_desc}, returns {expr}")
    else:
        parts.append(
            f"it examines input {cases} and, depending on which bit(s) of {cases} match, selects a {out_width} bit slice from b"
        )
        parts.append(f"otherwise returns a")

    return "; ".join(parts) + "."


def get_one_ep(reg_path, reg_name):
    with open(reg_path, 'r') as f:
        lines = f.readlines()

    func_lines = []
    inside_func = False
    start_func_re = re.compile(r'^function\s+\[\d+:\d+\]\s+(.*);')
    end_func_re = re.compile(r'^endfunction')

    documents = ""
    for line in lines:
        stripped_line = line.strip()

        # replace module name
        if stripped_line.startswith('module coi'):
            line = re.sub(r'module coi ', f'module {reg_name} ', line)

        # summary function code
        if end_func_re.match(stripped_line):
            inside_func = False
            func_lines.append(stripped_line)
            documents += f"(* {des_function_shorter(func_lines)} *)"
            func_lines = []
            continue
        if start_func_re.match(stripped_line) or inside_func:
            inside_func = True
            func_lines.append(stripped_line)
            continue

        line = re.sub(r'\n', '', line)
        documents += line
    return documents


def get_one_ep_ori(reg_path, reg_name):
    with open(reg_path, 'r') as f:
        lines = f.readlines()

    documents = ""
    for line in lines:
        stripped_line = line.strip()

        # replace module name
        if stripped_line.startswith('module coi'):
            line = re.sub(r'module coi ', f'module {reg_name} ', line)

        line = re.sub(r'\n', '', line)
        documents += line
    return documents


def generate_summary(input_dir, reg_list, output_dir, client, model="openai/gpt-oss-120b"):

    time_start = time.time()
    for reg in tqdm(reg_list):
        norm_reg = normalize_name(reg)

        if os.path.exists(f"{output_dir}/{norm_reg}.txt"):
            continue

        reg_path = f"{input_dir}/{norm_reg}.v"
        documents = get_one_ep(reg_path, norm_reg)

        system_prompt, user_prompt = get_prompt(documents)

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
        )
        summary_text = completion.choices[0].message.content.strip()

        with open(f"{output_dir}/{norm_reg}.txt", 'w') as f:
            f.write(summary_text)

    time_end = time.time()
    return time_end - time_start


def count_summary(input_dir, reg_list):
    token_count = {}
    for reg in tqdm(reg_list):
        norm_reg = normalize_name(reg)

        reg_path = f"{input_dir}/{norm_reg}.v"
        documents = get_one_ep(reg_path, norm_reg)

        num_tokens = count_tokens(documents)
        token_count[norm_reg] = num_tokens

    return token_count


if __name__ == '__main__':
    global data_dir, cmd
    data_dir = "../../data"
    cone_paths = [f"{data_dir}/cone", f"{data_dir}/pos/cone"]
    cmd_choice = ['ori', 'pos']

    model_name = "openai/gpt-oss-120b"
    client = OpenAI(
        base_url="TODO: URL",
        api_key='TODO: API_KEY',
    )

    with open('../../total_design_list_valid.json', 'r') as f:
        design_list = json.load(f)

    for type_id, cone_path in enumerate(cone_paths):
        cmd = cmd_choice[type_id]
        time_logfile = open(f"time_cost_{cmd}.log", "a", encoding="utf-8")
        for dataset in design_list.keys():
            design_names = design_list[dataset]
            for design in design_names:
                print(f"Processing Design: {design}...")
                with open(f"{data_dir}/labels/{design}/registers.json", 'r') as f:
                    reg_list = json.load(f)

                input_dir = f"{cone_path}/{design}"
                output_dir = f"{os.path.dirname(cone_path)}/summary/{design}"
                os.makedirs(output_dir, exist_ok=True)
                cost_time = generate_summary(input_dir, reg_list, output_dir, client, model_name)
                print(f"Design: {design} | Num Cones: {len(reg_list)} | Time used: {cost_time}", file=time_logfile)
        time_logfile.close()
