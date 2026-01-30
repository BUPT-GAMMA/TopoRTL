# coding=utf-8
import os, re
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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


def convert_one_design(data_dir, design, output_dir):
    design_dir = f"{data_dir}/{design}.v"
    print('Current Design: ', design)
    print('Current CMD: ', cmd)
    os.system(f'python3 analyze.py {design_dir} -N {design} -C {cmd} -O {output_dir}')


if __name__ == '__main__':
    global cmd
    data_dir = "../../data"
    cone_paths = [f"{data_dir}/cone", f"{data_dir}/pos/cone"]
    cmd_choice = ['ori', 'pos']

    with open('../../total_design_list_valid.json', 'r') as f:
        design_list = json.load(f)

    for type_id, cone_path in enumerate(cone_paths):
        cmd = cmd_choice[type_id]
        log_file = open(f"check_cone2graph_{cmd}.log", 'a', encoding="utf-8")
        # log_file = None
        for dataset in design_list.keys():
            design_names = design_list[dataset]
            for design in design_names:
                stats = {"design": design, "success": 0, "skipped": 0, "skipped_eps": []}
                with open(f"{data_dir}/labels/{design}/registers.json", 'r') as f:
                    reg_list = json.load(f)

                for reg in reg_list:
                    norm_reg = normalize_name(reg)

                    input_dir = f"{cone_path}/{design}"
                    output_dir = f"{os.path.dirname(cone_path)}/graph/{design}/"
                    if os.path.exists(f"{output_dir}/{norm_reg}_{cmd}.pkl"):
                        stats["success"] += 1
                        continue

                    os.makedirs(output_dir, exist_ok=True)
                    convert_one_design(input_dir, norm_reg, output_dir)

                    if os.path.exists(f"{output_dir}/{norm_reg}_{cmd}.pkl"):
                        stats["success"] += 1
                    else:
                        stats["skipped"] += 1
                        stats["skipped_eps"].append(norm_reg)

                print(f"Design: {stats['design']} | Total: {len(reg_list)} | Success: {stats['success']} | Skip: {stats['skipped']}", file=log_file)
                for ep in stats['skipped_eps']:
                    print(f"Pass: {ep}", file=log_file)
        log_file.close()
