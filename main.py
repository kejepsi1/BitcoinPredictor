import yfinance as yf
from pandas import DataFrame
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

df = DataFrame(yf.Ticker("BTC-USD").history(period="max"))
df = df[['Close', 'Volume']]
df['Wzrost_Jutro'] = (df['Close'].shift(-1) > df['Close']).astype(int)

df=df.dropna()
df = df.iloc[:-1]

df['Zwrot_1d'] = df['Close'].pct_change()
df['Srednia_7d'] = df['Zwrot_1d'].rolling(7).mean()
df['Zmiennosc_7d'] = df['Srednia_7d'].rolling(7).std()
df=df.dropna()


X = df[['Zwrot_1d', 'Srednia_7d', 'Zmiennosc_7d', 'Volume']]
y = df['Wzrost_Jutro']

punkt_podzialu = int(len(X)*0.8)

X_Train = X[:punkt_podzialu]
y_Train = y[:punkt_podzialu]
X_Test = X[punkt_podzialu:]
y_Test = y[punkt_podzialu:]

model = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=5, min_samples_split=20)
model.fit(X_Train, y_Train)
prognoza = model.predict(X_Test)
prognoza_trening = model.predict(X_Train)
accuracy_train = accuracy_score(y_Train, prognoza_trening)
print(f'Skutecznosc na treningu {round(accuracy_train*100, 2)}%')

accuracy = accuracy_score(y_Test, prognoza)
print(f'{round(accuracy*100,2)}%')
print(y_Test.value_counts(normalize=True)*100)

waznosc = model.feature_importances_
waznosc_cech = pd.Series(waznosc,index=X.columns)
waznosc_cech = waznosc_cech.sort_values(ascending=False)
print(round(waznosc_cech*100,2))

symulacja = df.iloc[punkt_podzialu:].copy()

symulacja['Prognoza'] = prognoza
symulacja['Zwrot_Jutro_Proc'] = symulacja['Zwrot_1d'].shift(-1)
symulacja['Zysk_Strategii']= symulacja['Prognoza'] * symulacja['Zwrot_Jutro_Proc']
symulacja = symulacja.dropna()
symulacja['Kapital_Strategia'] = (1 + symulacja['Zysk_Strategii']).cumprod()
symulacja['Kapital_Kup_i_Trzymaj'] = (1 + symulacja['Zwrot_Jutro_Proc']).cumprod()

print(f"Końcowy kapitał AI: {round(symulacja['Kapital_Strategia'].iloc[-1], 2)}$")
print(f"Końcowy kapitał Pasywny: {round(symulacja['Kapital_Kup_i_Trzymaj'].iloc[-1], 2)}$")

plt.figure(figsize=(10, 5))
plt.plot(symulacja.index, symulacja['Kapital_Strategia'], label='Moje AI', color='green')
plt.plot(symulacja.index, symulacja['Kapital_Kup_i_Trzymaj'], label='Tylko trzymanie BTC', color='gray', alpha=0.7)

plt.title('Porównanie Zysków: AI vs Rynek')
plt.ylabel('Wzrost kapitału (1 = start)')
plt.legend()
plt.grid(True)
plt.show()