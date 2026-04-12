import pandas as pd
import warnings
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Sample data (replace with your actual data)
data = [['milk', 'bread', 'egg'], 
	['milk', 'bread'], 
	['milk', 'bread', 'egg', 'banana'], 
	['milk', 'banana']]
te = TransactionEncoder()
te_ary = te.fit_transform(data)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Generate frequent itemsets
frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

# Generate association rules (suppressing the expected NaN division warning in mlxtend)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.75)

# Print the rules
for i in range(len(rules)):
    LHS = list(rules['antecedents'].iloc[i])
    RHS = list(rules['consequents'].iloc[i])
    support = rules['support'].iloc[i]
    confidence = rules['confidence'].iloc[i]
    #lift = rules['lift'].iloc[i]
    print(f"LHS: {LHS} -- RHS: {RHS}")
    print(f"Support: {support}")
    print(f"Confidence: {confidence}")
    #print(f"Lift: {lift}")
    print("---")
