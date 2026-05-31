import numpy as np
import pandas as pd


attribute_names = ['Gender', 'Occupation']
class_name = 'Purchase'
data1 = {
    'Gender': ['Male','Female','Male','Female','Male','Female','Male'],
    'Occupation' : ['Engineer','Doctor','Teacher', 'Engineer', 'Teacher','Doctor','Engineer'],
    'Purchase' : ['No', 'Yes', 'No', 'Yes' ,'No','Yes', 'Yes']
}

def gini_impurity (value_counts):
    n = value_counts.sum()
    p_sum = 0
    for key in value_counts.keys():
        p_sum = p_sum  +  (value_counts[key] / n ) * (value_counts[key] / n )
    gini = 1 - p_sum
    return gini

dataset = pd.DataFrame (data1, columns=data1.keys())

class_value_counts = dataset[class_name].value_counts()
print(f'Number of samples in each class is:\n{class_value_counts}')

gini_class = gini_impurity(class_value_counts)
print(f'\nGini Impurity of the class is {gini_class:.3f}')

def gini_split_a(attribute_name):
    attribute_values = dataset[attribute_name].value_counts()
    gini_A = 0
    for key in attribute_values.keys():
        df_k = dataset[class_name][dataset[attribute_name] == key].value_counts()
        n_k = attribute_values[key]
        n = dataset.shape[0]
        gini_A = gini_A + (( n_k / n) * gini_impurity(df_k))
    return gini_A

gini_attiribute ={}
for key in attribute_names:
    gini_attiribute[key] = gini_class-gini_split_a(key)
    print(f'Gini Gain for {key} is {gini_attiribute[key]:.3f}')