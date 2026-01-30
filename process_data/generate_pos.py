# coding=utf-8
import os, json
import sys
import re
import shutil


def vlg_clean(file):
    with open(file, "r") as f:
        content = f.read()

    content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)

    lines = [line for line in content.split('\n') if line.strip()]

    with open(file, "w") as f:
        f.write('\n'.join(lines))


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


def transform_one_ep(input_dir, output_dir, ep):

    # ====== Postive Transformation ======#
    #### 1. transformation commands ####
    trans1 = "opt_expr;\n"
    trans2 = "opt_merge;\n"
    trans3 = "opt_reduce;\n"

    #### 2. script generation ####
    with open(f"./tranform_{design}_{ep}.ys", 'w') as f:
        line = f"read_verilog -sv {input_dir}/{ep}.v\n"
        f.writelines(line)
        line = f"hierarchy -check -top coi\nproc\n"
        f.writelines(line)
        f.writelines(trans1)
        f.writelines(trans2)
        f.writelines(trans3)
        f.writelines("opt_clean;\n")
        line = f"write_verilog -noattr {output_dir}/{ep}.v\n"
        f.writelines(line)

    os.system(f"yosys -s tranform_{design}_{ep}.ys")
    os.remove(f"tranform_{design}_{ep}.ys")


if __name__ == '__main__':
    global data_dir
    data_dir = "../data"
    log_file = open("check_generate_pos.log", 'a', encoding="utf-8")

    with open('../total_design_list_valid.json', 'r') as f:
        design_list = json.load(f)

    for dataset in design_list.keys():
        design_names = design_list[dataset]
        for design in design_names:
            reg_list_path = f"{data_dir}/labels/{design}/registers.json"
            with open(reg_list_path, 'r') as f:
                reg_list = json.load(f)

            input_dir = f"{data_dir}/cone/{design}"
            output_dir = f"{data_dir}/pos/cone/{design}"
            os.makedirs(output_dir, exist_ok=True)

            stats = {"design": design, "success": 0, "skipped": 0, "skipped_eps": []}
            for ep in reg_list:
                norm_ep = normalize_name(ep)
                if os.path.exists(f"{output_dir}/{norm_ep}.v"):  # already exist
                    stats["success"] += 1
                    continue

                transform_one_ep(input_dir, output_dir, norm_ep)

                if os.path.exists(f"{output_dir}/{norm_ep}.v"):
                    stats["success"] += 1
                    vlg_clean(f"{output_dir}/{norm_ep}.v")
                else:
                    stats["skipped"] += 1
                    stats["skipped_eps"].append(norm_ep)
                    shutil.copy(f"{input_dir}/{norm_ep}.v", f"{output_dir}/{norm_ep}.v")

            print(f"Design: {stats['design']} | Total: {len(reg_list)} | Success: {stats['success']} | Skip: {stats['skipped']}", file=log_file)
            for ep in stats['skipped_eps']:
                print(f"Pass: {ep}", file=log_file)

    log_file.close()

