# PARTIE 1 : *****************************************************************
# importer la biblio qui lire les données : 
# dans cmd telecharger pandas : pip install pandas
import pandas as pd

#url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
#df = pd.read_csv(url)

df = pd.read_csv("titanic.csv")
# Vérifier la version installée
#print(pd.__version__)

# 1 : les types de données :
#print(df.dtypes)

# 2 : les premieres lignes :
#print(df.head())

# 3 : Vérification des valeurs manquantes par colonne
#valeurs_manquantes = df.isnull().sum()
#print(valeurs_manquantes)

# # PARTIE 2 : *****************************************************************
# # 1. Gestion des valeurs manquantes :

# # 1. Imputation des variables numériques (Age) par la médiane
# # On utilise la médiane car elle est moins sensible aux valeurs extrêmes que la moyenne
#df['Age'] = df['Age'].fillna(df['Age'].median())
#print(df.isnull().sum())

# # 2. Imputation des variables catégorielles (Embarked) par le mode
# # .mode() retourne une Série, on prend donc l'indice [0]
#mode_embarked = df['Embarked'].mode()[0]
#df['Embarked'] = df['Embarked'].fillna(mode_embarked)
#print(df.isnull().sum())

# # 3. Suppression des colonnes trop vides (> 40%)
# # La colonne 'Cabin' a généralement plus de 70% de valeurs manquantes
#df.drop(columns=['Cabin'], inplace=True, errors='ignore')
#print(df.isnull().sum())

# 2. Gestion des valeurs aberrantes :

import seaborn as sns
import matplotlib.pyplot as plt


# 1 : Détecter les valeurs aberrantes (outliers) avec Boxplot

#sns.boxplot(x=df['Fare'])
#plt.title("Détection des valeurs aberrantes pour le tarif (Fare)")
#plt.show()

# 1 : Remplacez les valeurs aberrantes par la médiane de la variable.
#  Calcul du premier (Q1) et troisième (Q3) quartile
#Q1 = df['Fare'].quantile(0.25)
#Q3 = df['Fare'].quantile(0.75)
#IQR = Q3 - Q1

# Définition des bornes
#borne_inf = Q1 - 1.5 * IQR
#borne_sup = Q3 + 1.5 * IQR

# Remplacement des valeurs hors bornes par la médiane
#mediane_fare = df['Fare'].median()
#df.loc[(df['Fare'] < borne_inf) | (df['Fare'] > borne_sup), 'Fare'] = mediane_fare

#print("Valeurs aberrantes traitées.")

# 2 : supprimez les lignes contenant des valeurs aberrantes :
# Calcul des quartiles
""" 
Q1 = df['fare'].quantile(0.25)
Q3 = df['fare'].quantile(0.75)
IQR = Q3 - Q1

# Définition des bornes
borne_inferieure = Q1 - 1.5 * IQR
borne_superieure = Q3 + 1.5 * IQR
df_propre = df[(df['fare'] >= borne_inferieure) & (df['fare'] <= borne_superieure)]

print(f"Nombre de lignes avant : {len(df)}")
#print(f"Nombre de lignes après : {len(df_propre)}")
"""

# # PARTIE 3  : *****************************************************************

# 1. LES COLONNES CATÉGORIELLES
# On cherche les colonnes de type 'object' (texte)
#cols_categoriques = df.select_dtypes(include=['object', 'string']).columns
#print("Colonnes à encoder :", list(cols_categoriques))



# 2 : Application du One-Hot Encoding sur la colonne 'Sex'
# drop_first=True permet d'éviter la redondance (piège de la multicolinéarité)
#df = pd.get_dummies(df, columns=['Sex'], drop_first=True)
#print(df[['Sex_male']].head())


# 3. Pour les variables ordinales (par exemple, "Classe"), vous pouvez les encoder numériquement (1 pour "1ère classe", 2 pour "2ème classe", etc.).
         # Méthose 1 : Définir l'ordre logique dans un dictionnaire
"""mapping_ordre = {
"First": 1,
"Second": 2,
"Third": 3
}"""
         # Méthode 2 : avec replace , Appliquer la transformation
#df['Pclass'] = df['Pclass'].replace({"First": 1, "Second": 2, "Third": 3})

#  2. Normalisation et Standardisation des données :
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

#etape 1 : SÉLECTION DES COLONNES NUMÉRIQUES , On travaille sur l'Age et le Fare (Prix du billet)
#cols_numeriques = ['Age', 'Fare']

# 1. NORMALISATION (Min-Max Scaling) -> Intervalle [0, 1]
#scaler = MinMaxScaler()
#df[cols_numeriques] = scaler.fit_transform(df[cols_numeriques])
#print(df[cols_numeriques].head())
#vérifier Résultat attendu :
"""min : 0.0 pour toutes les colonnes.
max : 1.0 pour toutes les colonnes."""
#print(df[cols_numeriques].describe().loc[['min', 'max']])


# 2 : Standardisation (Z-score)

from sklearn.preprocessing import StandardScaler

# 1. Initialiser le scaler spécifique pour la Standardisation
#scaler_std = StandardScaler()

# 2. Utiliser LE BON scaler (scaler_std) pour la transformation
# fit_transform calcule la moyenne et l'écart-type, puis applique : (x - moy) / std
#df_std = pd.DataFrame(scaler_std.fit_transform(df[cols_numeriques]), columns=cols_numeriques)

# 3. Vérification des statistiques
#print(df_std.describe().round(2))


# 3. COMPARAISON DES DISTRIBUTIONS (Visualisation)
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))

#     # --- Histogramme Avant Transformation (Original) ---
#     sns.histplot(df['Age'], kde=True, ax=axes[0], color='blue')
#     axes[0].set_title(f"Original (Age)\nMin: {df['Age'].min()}, Max: {df['Age'].max()}")

#     # --- Histogramme Après Normalisation ---
#     sns.histplot(df_normalized['Age'], kde=True, ax=axes[1], color='green')
#     axes[1].set_title("Normalisation (Min-Max)\nValeurs entre [0, 1]")

#     # --- Histogramme Après Standardisation ---
#     sns.histplot(df_standardized['Age'], kde=True, ax=axes[2], color='red')
#     axes[2].set_title("Standardisation (Z-score)\nMoyenne = 0")

#     plt.tight_layout()
#     plt.show()


# PARTIE 4 : *****************************************************************
# 1 :  Identification du déséquilibre
#counts = df['survived'].value_counts()
#percentage = df['survived'].value_counts(normalize=True) * 100
#print(counts)
#print(f"Pourcentage :\n{percentage}")
#print(df['survived'].value_counts())

import seaborn as sns
import pandas as pd

# Charge une version propre et standardisée
df = sns.load_dataset('titanic')

# Ici, 'survived' fonctionnera à coup sûr
print(df['survived'].value_counts())




"""

Fonctions utilisées :

    ---  value_counts() : Cette fonction de Pandas compte le nombre d'apparitions de chaque valeur unique dans une colonne.

        Pourquoi ? Elle permet de voir instantanément si une classe domine l'autre (ex: 549 décès contre 342 survivants).

    ----normalize=True : C'est un paramètre de value_counts() qui transforme les nombres bruts en proportions (0.61 au lieu de 549). 
    
         Multiplier par 100 donne le pourcentage.

"""


# 2. Gestion du déséquilibre

"""
from sklearn.utils import resample
# Séparer les classes
df_majoritaire = df[df.survived == 0]
df_minoritaire = df[df.survived == 1]

# Réduire la classe majoritaire
df_majoritaire_downsampled = resample(df_majoritaire,replace=False,n_samples=len(df_minoritaire),random_state=42)

# Fusionner les deux
df_balanced = pd.concat([df_majoritaire_downsampled, df_minoritaire])

"""