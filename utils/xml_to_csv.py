# utils/xml_to_csv.py
import os
import pandas as pd
import xml.etree.ElementTree as ET

import os

# Dynamically get the path to the annotations folder from project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
annotation_path = os.path.join(project_root, 'dataset', 'annotations')


def xml_to_csv(path):
    xml_list = []
    for xml_file in os.listdir(path):
        if not xml_file.endswith('.xml'):
            continue
        tree = ET.parse(os.path.join(path, xml_file))
        root = tree.getroot()
        for member in root.findall('object'):
            value = (
                root.find('filename').text,
                int(root.find('size/width').text),
                int(root.find('size/height').text),
                member.find('name').text,
                int(member.find('bndbox/xmin').text),
                int(member.find('bndbox/ymin').text),
                int(member.find('bndbox/xmax').text),
                int(member.find('bndbox/ymax').text)
            )
            xml_list.append(value)
    column_name = ['filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax']
    return pd.DataFrame(xml_list, columns=column_name)

if __name__ == "__main__":
    image_path = annotation_path

    df = xml_to_csv(image_path)
    df.to_csv('./dataset/labels.csv', index=False)
    print('Successfully converted xml to csv.')
