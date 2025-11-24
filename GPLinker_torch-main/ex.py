import json


def extract_text_and_save(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as infile, \
            open(output_file_path, 'w', encoding='utf-8') as outfile:
        for line in infile:
            item = json.loads(line.strip())
            new_item = {"text": item["text"]}  # 只保留text字段构建新的JSON对象
            json.dump(new_item, outfile, ensure_ascii=False)
            outfile.write('\n')  # 写入换行符，保持jsonl格式


if __name__ == "__main__":
    input_file_path = '/root/data1/GPLinker_torch-main/datasets/CMeIE_dev.json'  # 这里替换为你的原始JSON文件路径
    output_file_path = '/root/data1/GPLinker_torch-main/datasets/CMeIE_test.json'  # 保存提取内容的新JSON文件路径
    extract_text_and_save(input_file_path, output_file_path)
    