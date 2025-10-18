print('hello world 0')

from autogluon.tabular import TabularDataset, TabularPredictor

print('hello world')

data_url = 'https://raw.githubusercontent.com/mli/ag-docs/main/knot_theory/'
train_data = TabularDataset(f'{data_url}train.csv')
train_data.head()

print('hello world 2')

label = 'signature'
train_data[label].describe()

print('hello world 3')

predictor = TabularPredictor(label=label).fit(train_data)

print('hello world 4')

test_data = TabularDataset(f'{data_url}test.csv')

print('hello world 5')

y_pred = predictor.predict(test_data.drop(columns=[label]))
y_pred.head()

print('hello world 6')

predictor.evaluate(test_data, silent=True)

print('hello world 7')

predictor.leaderboard(test_data)
