# coding=utf-8
import os
import re
import json
import copy
from collections import defaultdict

VERILOG_KEYWORDS = {
    "input", "output", "reg", "wire",
    "assign", "always", "if", "else",
    "posedge", "negedge", "$signed",
    "initial", "begin", "end", "module", "endmodule"
}


class SignalFlowTracer:
    DATA_TYPE = 'data'
    CONTROL_TYPE = 'control'
    UNKNOWN_TYPE = 'unknown'

    def __init__(self, ep_name: str):
        self.ep_name = ep_name
        self.signal_types = {ep_name: self.DATA_TYPE}

    def update_signal(self, signal_name, flow_type):
        if not signal_name:
            print("Warning: Attempted to update type for an empty signal name.")
            raise ValueError

        if flow_type not in [self.DATA_TYPE, self.CONTROL_TYPE]:
            print(f"Warning: Invalid flow_type '{flow_type}' for signal '{signal_name}'. Not updated.")
            raise ValueError

        current_type = self.signal_types.get(signal_name, self.UNKNOWN_TYPE)

        if current_type == self.DATA_TYPE and flow_type == self.CONTROL_TYPE:
            return

        self.signal_types[signal_name] = flow_type

    def get_signal_type(self, signal_name):
        return self.signal_types.get(signal_name, self.UNKNOWN_TYPE)

    def update_flow(self, lhs_signal, rhs_cond_set, rhs_data_set):
        """
        Updates flow types for RHS signals based on the LHS signal's type and pre-categorized RHS sets.
        """
        if not lhs_signal:
            print("Warning: update_flow called with an empty lhs_signal name.")
            raise ValueError

        lhs_type = self.get_signal_type(lhs_signal)

        if lhs_type == self.UNKNOWN_TYPE:
            lhs_type = self.DATA_TYPE

        # --- Rule 1: If LHS is CONTROL, all RHS signals (both cond and data paths) become CONTROL ---
        if lhs_type == self.CONTROL_TYPE:
            for sig_name in rhs_cond_set:
                self.update_signal(sig_name, self.CONTROL_TYPE)
            for sig_name in rhs_data_set:
                self.update_signal(sig_name, self.CONTROL_TYPE)
            return

        # --- Rule 2: LHS is DATA (or was UNKNOWN and now treated as DATA) ---
        # Signals in the condition set become CONTROL
        for sig_name in rhs_cond_set:
            self.update_signal(sig_name, self.CONTROL_TYPE)

        # Signals in the data set become DATA (respecting sticky control)
        for sig_name in rhs_data_set:
            self.update_signal(sig_name, self.DATA_TYPE)

    def get_all_signal_types(self):
        """Returns a copy of the internal signal_types dictionary for inspection."""
        return self.signal_types.copy()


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


def extract_signals(line_content):
    '''
    Extract signals from any line except always line
    '''
    temp_content = line_content.replace(';', '')
    temp_content = temp_content.split(' ')

    # for each element in temp_content, split by ','/'('/')'/'!'
    tokens = []
    for token in temp_content:
        subtokens = re.split(r'[,\(\)!@]', token)
        tokens.extend(subtokens)

    signal_names = []
    for temp in tokens:
        # filter temp_content by VERILOG_KEYWORDS
        if temp in VERILOG_KEYWORDS:
            continue

        # extract _xx_ type signal
        if re.fullmatch(r"^_[0-9]+_", temp):
            signal_names.append(temp)
            continue
        # extract _xx_[xx:xx] type signal: _001_[1:0], _1070_[$signed(_0772_) +: 1]
        if re.findall(r"^_(.*)_(\[(.*))", temp):
            temp = re.findall(r"^_(.*)_(\[(.*))", temp)[0][0]
            signal_names.append('_' + temp + '_')
            continue

        # remove operator/width etc.
        if not bool(re.search("[a-zA-Z]", temp)):
            continue
        # remove constance
        if temp[0].isdigit():
            continue

        if (not temp.startswith('\\')) and re.findall(r"^(.*)(\[(.*))", temp):
            temp = re.findall(r"^(.*)(\[(.*))", temp)[0][0]

        signal_names.append(temp)

    return list(set(signal_names))


def extract_signal_flows(rhs_expr):
    rhs_expr = rhs_expr.strip()

    condition_signals = set()
    data_signals = set()

    # Step 1: Check ternary operator: cond ? true_expr : false_expr
    ternary_match = re.match(r"(.*)\?(.*):(.*)", rhs_expr)
    if ternary_match:
        cond_part = ternary_match.group(1).strip()
        true_part = ternary_match.group(2).strip()
        false_part = ternary_match.group(3).strip()

        condition_signals.update(extract_signals(cond_part))
        data_signals.update(extract_signals(true_part))
        data_signals.update(extract_signals(false_part))

        return condition_signals, data_signals

    # # Step 2: Check comparison operator: ==, !=, >=, <=, >, <
    # comp_ops = ['==', '!=', '>=', '<=', '>', '<']
    # for op in comp_ops:
    #     if op in rhs_expr:
    #         condition_signals.update(extract_signals(rhs_expr))
    #         return condition_signals, set()

    # Step 3: Fallback - treat everything as data flow
    data_signals.update(extract_signals(rhs_expr))
    return set(), data_signals


def parse_vlg(lines):
    # def_dict = {}
    # define def_dict's element as  list because signal may have two declaration: input xx; reg xx;
    def_dict = defaultdict(list)
    comb_assign_dict = defaultdict(list)

    is_func = False
    func_name = ''
    for idx, line in enumerate(lines):
        stripped_line = line.strip()

        # Skip empty, comments, attributes
        if (not stripped_line) or stripped_line.startswith('//') or stripped_line.startswith("(*") or stripped_line.startswith('/'):
            continue

        # Skip module line
        if stripped_line.startswith('module'):
            continue

        # Add function definition
        if stripped_line.startswith('function'):
            func_name = re.findall(r"^(function) (\[(.*)\]) (.*);", stripped_line)[0][-1]
            comb_assign_dict[func_name].append(idx)
            is_func = True
            continue
        elif stripped_line.startswith('endfunction'):
            comb_assign_dict[func_name].append(idx)
            is_func = False
            func_name = ''
            continue

        if is_func:
            assert func_name != ''
            comb_assign_dict[func_name].append(idx)
            continue

        # identify definition line
        if re.findall(r"^(reg|wire|input|output) ", stripped_line):
            if '=' in stripped_line:
                def_line = re.findall(r"(.*)=(.*)", stripped_line)[0][0]
            else:
                def_line = stripped_line
            # extract signal names
            variables = extract_signals(def_line)
            # print(f"[{idx}] Def: {variables[0]}")
            assert len(variables) == 1
            # def_dict[variables[0]] = idx
            def_dict[variables[0]].append(idx)

        # identify assign line
        assign_match = re.match(r"^(?:wire|assign)\s+(.*?)\s*=\s*(.*);$", stripped_line)
        if assign_match:
            LHS = assign_match.group(1)
            RHS = assign_match.group(2)
            LHS_list = extract_signals(LHS)
            RHS_cond_set, RHS_data_set = extract_signal_flows(RHS)
            RHS_set = RHS_cond_set | RHS_data_set
            # print(f'[{idx}] Processing Assign...')
            # print(LHS_list, RHS_cond_set, RHS_data_set)
            for LHS in LHS_list:
                comb_assign_dict[LHS].append((idx, RHS_set, RHS_cond_set, RHS_data_set))

    return def_dict, comb_assign_dict


def extract_one_ep_trace(ep, lines, def_dict, comb_assign_dict, flow_tracer):
    # 1. Verify ep_name is a register and find its driving always block
    assert ep in def_dict, print(f"Error: Definition for endpoint '{ep}' not found in def_dict.")
    # ep_def_line_idx = def_dict[ep]
    # original_ep_def_line = lines[ep_def_line_idx].strip()
    ep_def_line_idx_list = def_dict[ep]
    original_ep_def_line = lines[ep_def_line_idx_list[-1]].strip()
    assert 'reg' in original_ep_def_line, print(f"Error: Endpoint '{ep}' is not defined as a 'reg' in def_dict.")

    capturing_always = False
    ep_always_blocks = []
    RHS_set = set()
    for line_idx, line_content in enumerate(lines):
        stripped = line_content.strip()
        if stripped.startswith("always") and ('posedge' in stripped or 'negedge' in stripped):
            capturing_always = True

        if re.findall(r"^(reg|wire|assign|input|output) ", stripped):
            capturing_always = False

        if capturing_always:
            assign_seq_pattern = r".*\b{0}\b\s*(\[\s*.*?\s*\])?\s*<=\s*(.*?);".format(re.escape(ep))
            match = re.findall(assign_seq_pattern, stripped)
            if match:
                rhs_expr = match[0][1]
                rhs_signals = extract_signals(rhs_expr)
                # skip constance
                if len(rhs_signals) != 0:
                    RHS_set.update(rhs_signals)
                    ep_always_blocks.append(f"  always @(posedge clk) begin\n    {ep} <= {rhs_expr};\n  end")
    assert len(ep_always_blocks) != 0, print(f"Error: Endpoint '{ep}' is not assigned as a sequential signal")
    # print(ep_always_blocks)

    # 2. extract signals and corresponding lines iteratively
    add_set, un_add_set = set(), set()
    in_set, out_set = set(), set()
    coi_dict = {}
    assert len(RHS_set) != 0, print(f"Error: Endpoint '{ep}' is assigned as a constance")
    for s in RHS_set:
        flow_tracer.update_signal(s, 'data')
        # def_idx = def_dict[s]
        def_idx = def_dict[s][0]
        def_line = lines[def_idx]

        stripped_line = def_line.strip()
        if re.findall(r"^(input) ", stripped_line):
            in_set.add(s)
        elif re.findall(r"^(output) ", stripped_line):
            out_set.add(s)
        elif re.findall(r"^(reg) ", stripped_line):
            def_line = def_line.replace('reg', 'input', 1)
            in_set.add(s)
        coi_dict[def_idx] = def_line

        if s in comb_assign_dict:
            comb_line = comb_assign_dict[s]
            for comb_idx, comb_set, comb_cond_set, comb_data_set in comb_line:
                coi_dict[comb_idx] = lines[comb_idx]
                add_set.add(ep)
                un_add_set = un_add_set | comb_set
                flow_tracer.update_flow(s, comb_cond_set, comb_data_set)
    # print(coi_dict)
    # print(add_set, un_add_set)
    # print(in_set, out_set)

    while True:
        todo_set = un_add_set - add_set
        # print(f"Before: {un_add_set - add_set}")
        # before_len = len(todo_set)

        for s in todo_set.copy():
            # print(f"Processing Signal: {s}")
            # print(f"Location: Def: {s in def_dict} | Comb: {s in comb_assign_dict}")
            # if s is a common signal, it must in def_dict;
            # otherwise s is a function, it must in comb_assign_dict
            assert s in def_dict or s in comb_assign_dict, print(f"[ERROR] Can't identify signal: {s}")

            if s in def_dict:
                # def_idx = def_dict[s]
                def_idx = def_dict[s][0]
                def_line = lines[def_idx]

                stripped_line = def_line.strip()
                if re.findall(r"^(input) ", stripped_line):
                    in_set.add(s)
                elif re.findall(r"^(output) ", stripped_line):
                    out_set.add(s)
                elif re.findall(r"^(reg) ", stripped_line):
                    def_line = def_line.replace('reg', 'input', 1)
                    in_set.add(s)
                coi_dict[def_idx] = def_line
                add_set.add(s)

            if s in comb_assign_dict:
                comb_line = comb_assign_dict[s]
                # signal is a function
                # if len(comb_line) != 1:
                if isinstance(comb_line[0], int):
                    # print(s)
                    # print(comb_line)
                    for func_id in comb_line:
                        coi_dict[func_id] = lines[func_id]
                else:
                    for (comb_idx, comb_set, comb_cond_set, comb_data_set) in comb_line:
                        coi_dict[comb_idx] = lines[comb_idx]
                        un_add_set = un_add_set | comb_set
                        # note: update the type of the next level signals for s
                        flow_tracer.update_flow(s, comb_cond_set, comb_data_set)
                add_set.add(s)

        after_len = len(un_add_set - add_set)
        # print(f"After: {un_add_set - add_set}")
        # if (after_len <= 0) or (before_len == after_len):
        #     break
        if after_len == 0:
            break

    # 3. write sub verilog code
    out_set.add(ep)
    ep_lines = []
    # module_line = 'module coi (clk, rst, '
    module_line = 'module coi (clk, '
    for in_pin in in_set:
        module_line += in_pin + ', '
    for idx, out_pin in enumerate(out_set):
        if idx != len(out_set) - 1:
            module_line += out_pin + ', '
        else:
            module_line += out_pin
    module_line += ');\n'
    ep_lines.append(module_line)
    ep_lines.append("  input clk;\n")
    # ep_lines.append("  input rst;\n")
    # ep_lines.append(lines[def_dict[ep]].replace('reg', 'output'))
    # ep_lines.append(lines[def_dict[ep]])
    ep_lines.append(lines[def_dict[ep][0]].replace('reg', 'output', 1))
    ep_lines.append(lines[def_dict[ep][-1]])
    for i in sorted(coi_dict):
        ep_lines.append(coi_dict[i])
    for always_block in ep_always_blocks:
        ep_lines.append(always_block)
    ep_lines.append('\nendmodule')
    print(f"Successfully extract: {ep}")

    input_type_dict = {'control': [], 'data': []}
    for in_pin in in_set:
        in_type = flow_tracer.get_signal_type(in_pin)
        input_type_dict[in_type].append(in_pin)

    return ep_lines, input_type_dict


def check_verilogs(design_name, verilog_paths):
    print(f"Checking: {design_name}...")
    ys_scr = f"./check_{design_name}_extract_graph.ys"
    with open(ys_scr, 'w') as f:
        for verilog_path in verilog_paths:
            f.writelines(f"read_verilog {verilog_path}\n")
            f.writelines(f"check\n")
            f.writelines(f"design -reset\n")
    os.system(f"yosys -s {ys_scr}")
    os.remove(ys_scr)


def extract_eps(design_name, verilog_dir, ep_list_dir, design_connect_dir, output_dir):
    print(f'------------------ Processing: {design_name} ------------------')

    design_connect = {}

    with open(f"{verilog_dir}/{design_name}.v", 'r') as f:
        lines = f.readlines()

    def_dict, comb_assign_dict = parse_vlg(lines.copy())

    with open(f"{ep_list_dir}/registers.json", 'r') as f:
        reg_list = json.load(f)

    verilog_paths = []
    for ep in reg_list:
        norm_ep = normalize_name(ep)
        flow_tracer = SignalFlowTracer(norm_ep)
        ep_lines, input_type_dict = extract_one_ep_trace(norm_ep, lines.copy(), def_dict.copy(), comb_assign_dict.copy(), flow_tracer)
        design_connect[norm_ep] = input_type_dict
        os.makedirs(f"{output_dir}/{design_name}", exist_ok=True)
        with open(f"{output_dir}/{design_name}/{norm_ep}.v", 'w') as f:
            for line in ep_lines:
                f.write(line)
        verilog_paths.append(f"{output_dir}/{design_name}/{norm_ep}.v")

    with open(f"{design_connect_dir}/{design_name}.json", 'w') as f:
        json.dump(design_connect, f, indent=2)

    check_verilogs(design_name, verilog_paths)


if __name__ == "__main__":
    verilog_dir = "../data/rtl"
    labels_dir = "../data/labels"
    output_dir = '../data/cone'
    design_connect_dir = '../data/connect'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(design_connect_dir, exist_ok=True)

    with open('../total_design_list_valid.json', 'r') as f:
        design_list = json.load(f)

    for dataset in design_list.keys():
        design_names = design_list[dataset]
        for design_name in design_names:
            ep_list_dir = f"{labels_dir}/{design_name}"
            if os.path.exists(f"{design_connect_dir}/{design_name}.json"):
                pass
            else:
                extract_eps(design_name, verilog_dir, ep_list_dir, design_connect_dir, output_dir)


