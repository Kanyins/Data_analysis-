#!/usr/bin/env python
# coding: utf-8

# # Lung Cancer Prediction Using Machine Learning

# # Introduction

# This study uses machine learning to predict lung cancer levels in patients via survey data. The dataset includes a variety of lifestyle and health markers associated with lung cancer, such as smoking habits and exposure to air pollution. The goal is to develop and evaluate a variety of models to see how well this models can predict the presence of cancer: "Yes" or "No".
# Our machine learning methods include Support Vector Machine (SVM), Logistic Regression, and a voting classifier that combines these models. These algorithms will be adjusted and evaluated based on the given features to determine their accuracy, precision, recall, and F1-score for diagnosing the severity of lung cancer. Early and accurate detection, prompt intervention and treatment can be facilitated.
# to further explain the model interpretability explainable ai was ultilised 
# Enhancing Lung Cancer Prognostics:  An Investigation of Machine Learning Algorithms in Terms of Performance and Feature Importance

# # Models to be used
# - Support Vector Machine
# - Logistic Regression
# - Ensemble Method (Voting Classifier)

# # Importing Libraries

# In[1]:


# Classic Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Advanced Visualization Libraries
from plotly import graph_objs as go
import plotly.express as px
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from plotly.offline import init_notebook_mode, iplot
init_notebook_mode(connected = True) #enables plotly plots to be displayed in notebook
import altair as alt

#Models
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

#Metrics, Preprocessing and Tuning Tools
from sklearn import preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
from sklearn.metrics import auc
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
import missingno as msno
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from imblearn.over_sampling import SMOTE

#Customization
import warnings
warnings.filterwarnings("ignore")


# #### Import and Load Dataset

# In[2]:


# cancerpatient data from kaggle
#df = pd.read_csv(r"C:\Users\user\Documents\Work\Kayins\surveylungcancer.csv")
df = pd.read_csv("surveylungcancer.csv")


# ### View the datasets

# In[3]:


# cancerpatient data from kaggle 
df.head()


# In[4]:


df.tail(5)


# ### Data Description
# 
# The effectiveness of cancer prediction system helps the people to know their cancer risk with low cost and it also helps the people to take the appropriate decision based on their cancer risk status. The data is collected from the website online lung cancer prediction system .
# 
# - Total no. of attributes:16
# - No .of instances:309
# - Attribute information:
# 
#  1. Gender: M(male), F(female)
#        
#  2. Age: Age of the patient
#        
#  3. Smoking: YES=2 , NO=1.
#        
#  4. Yellow fingers: YES=2 , NO=1.
#        
#  5. Anxiety: YES=2 , NO=1.
#        
#  6. Peer_pressure: YES=2 , NO=1.
#        
#  7. Chronic Disease: YES=2 , NO=1.
#        
#  8. Fatigue: YES=2 , NO=1.
#        
#  9. Allergy: YES=2 , NO=1.
#        
#  10. Wheezing: YES=2 , NO=1.
#        
#  11. Alcohol: YES=2 , NO=1.
#        
#  12. Coughing: YES=2 , NO=1.
#        
#  13. Shortness of Breath: YES=2 , NO=1.
#        
#  14. Swallowing Difficulty: YES=2 , NO=1.
#        
#  15. Chest pain: YES=2 , NO=1.
#        
#  16. Lung Cancer: YES , NO.
# 
# 

# # Understanding the Data

# In[5]:


# Overview of Dataset
df.info()#row and columns


# In[6]:


# Statistical Description of Numeric columns
#To understand pattern to check if there is outliners,
def descriptive_stats(df):
    desc = df.describe().astype(int).T
    desc_df = pd.DataFrame(index = df. columns,
                          columns = desc.columns,
                          data = desc)
    f, ax = plt.subplots(figsize = (18, 8))
    sns.heatmap(desc,
               annot = True,
               cmap = "gray",
               fmt = ".2f",
               ax = ax,
               linecolor = "white",
               linewidths = 1.5,
               cbar = False,
               annot_kws = {"size" : 15})
    plt.xticks(size = 15)
    plt.yticks(size = 15, rotation = 0)
    plt.title("Descriptive Statistics", size = 15)
    plt.show()


print(descriptive_stats(df))


# In[7]:


# Check for Missing values
df.isnull().sum()

There are no null values in the dataset
# In[8]:


# Checking the Dimensionality of the dataset
df.shape


# In[9]:


def grab_col_names(dataframe, cat_th=10, car_th=20):# used for resuability

    # cat_cols, cat_but_car
     #checks if the datastype is an object
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes == "O"]
     #numerical if the datatype is not an object 
    num_but_cat = [col for col in dataframe.columns if dataframe[col].nunique() < cat_th and
                   dataframe[col].dtypes != "O"]
     #categorical but unique
    cat_but_car = [col for col in dataframe.columns if dataframe[col].nunique() > car_th and
                   dataframe[col].dtypes == "O"]
    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    # num_cols
    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes != "O"]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    print(" RESULT ".center(50, "-"))
    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f'cat_cols: {len(cat_cols)}')
    print(f'num_cols: {len(num_cols)}')
    print(f'cat_but_car: {len(cat_but_car)}')
    print(f'num_but_cat: {len(num_but_cat)}')
    print("".center(50, "-"))
    
    

    return cat_cols, num_cols, cat_but_car

cat_cols, num_cols, cat_but_car = grab_col_names(df)
print("Categorical Columns:", cat_cols)
print("Numerical Columns:", num_cols)
print("Categorical but Cardinal Columns:", cat_but_car)


# * The DataFrame has 309 rows and 16 columns.
# * There are 15 categorical columns (cat_cols).
# * There are 1 numerical columns (num_cols).
# * There are 0 high cardinality categorical columns (cat_but_car).
# * There are 13 numeric columns that are considered categorical due to having fewer unique values than the threshold (num_but_cat).

# ### Feature Engineering for Visualization purpose

# In[10]:


# Make a copy of original data, for viz use
df1 = df.copy()
df1.head()


# In[11]:


# Convert categorical variables to appropriate data types for visualization
#label mapping/value mapping
df1['GENDER'] = df1['GENDER'].map({'M': 'Male', 'F': 'Female'})


# In[12]:


df1.columns


# In[13]:


# Define a general mapping for columns with a scale of 1-10
scale_map = {
    1: 'NO',
    2: 'YES',
}

# List of columns to map
columns_to_map = [ 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY','PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE ', 'ALLERGY ', 'WHEEZING',
     'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH','SWALLOWING DIFFICULTY', 'CHEST PAIN']

# Apply the mapping to the respective columns
for col in columns_to_map:
    df1[f'{col}'] = df1[col].map(scale_map)

# Print the updated dataframe to verify
df1.head()


# In[14]:


# df['SMOKING_to_map']=df['SMOKING'].map(scale_map)
# df['SMOKING_to_map']


# # Data Visualization

# In[15]:


import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import iplot

# Function for Target variable chart
def tar_var_summary(df, tar_var):
    # Updated color palette
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=('Countplot', 'Percentages'),
                        specs=[[{"type": "xy"}, {'type': 'domain'}]])

    x = [str(i) for i in df[tar_var].value_counts().index]# category yes or no
    y = df[tar_var].value_counts().values.tolist() #holds the count of each category 

    fig.add_trace(go.Bar(x=x, y=y, text=y,
                         textposition="auto",
                         showlegend=False,
                         marker=dict(color=colors,# create a dictionary and stoe the color
                                     line=dict(color='black', width=2))),
                  row=1, col=1)

    fig.add_trace(go.Pie(labels=df[tar_var].value_counts().keys(),#
                         values=df[tar_var].value_counts().values,#dISPLAY THE percentage 
                         pull=[0, 0.25],
                         showlegend=False,
                         hoverinfo='label+percent',
                         textinfo='label+percent',
                         textfont_size=15,
                         textposition='auto',
                         marker=dict(colors=colors,
                                     line=dict(color='black', width=2))),
                  row=1, col=2)

    fig.update_layout(title={'text': "Distribution of the Target Variable",
                             'y':0.9,
                             'x':0.5,
                             'xanchor': 'center',
                             'yanchor': 'top'},
                      template='plotly_white',
                      yaxis=dict(showgrid=False))

    iplot(fig)


# In[16]:


# Plot for Target Variable
#calling the function created which is tar var summary
tar_var_summary(df,'LUNG_CANCER')


# In[17]:


# Function for a Subplot of Univariate Analysis for variables
def cat_var_summary(df1, cat_var):
     # Define a list of colors 
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']
 # 'Countplot' for frequency distribution and 'Percentages' as a pie chart
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=('Countplot', 'Percentages'),
                        specs=[[{"type": "xy"}, {'type': 'domain'}]])
# Extract unique category labels as strings and their corresponding counts
    x = [str(i) for i in df1[cat_var].value_counts().index]
    y = df1[cat_var].value_counts().values.tolist()

    fig.add_trace(go.Bar(x = x, y = y, text = y,
                         textposition = "auto",
                       showlegend = False,
                        marker=dict(color=colors,
                              line = dict(color = 'black',
                                          width = 2))), row=1, col=1)

    # Add a pie chart for category percentages
    fig.add_trace(go.Pie(labels = df1[cat_var].value_counts().keys(),
                         values = df1[cat_var].value_counts().values,
                         hoverinfo ='label',
                  textinfo ='percent',
                  textfont_size = 20,#text size
                  textposition ='auto',#centerialise the text
                  marker=dict(colors=colors,
                              line = dict(color = 'black',
                                          width = 2))), row=1, col=2)

#Title to each plot
    fig.update_layout(title={'text': cat_var,
                         'y':0.9,
                         'x':0.5,
                         'xanchor': 'center',
                         'yanchor': 'top'},
                  template='plotly_white')

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    iplot(fig)


# In[18]:


for i in cat_cols:
    cat_var_summary(df1, i)


# In[19]:


# Distribution of Age with Target variable
# Set the figure size for the plot
plt.figure(figsize=(10, 6))
# Define a color palette for the 'LUNG_CANCER'
palette = {
    'NO': 'green',
    'YES': 'blue'
}
# Create a histogram with KDE(Pattern)
sns.histplot(data=df, x='AGE', hue= 'LUNG_CANCER', kde=True, multiple='stack', palette = palette)
plt.title('Age Distribution for Cancer Patients')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()


# #### The histogram indicates that patients between age 50 and 80 have been noticed to have lungs cancer. The peak drops showing older age between 80-90 are not likely to hae lung cancer.

# In[20]:


import plotly.express as px
# Create the 3D scatter plot which helps to visualise more complex relationship
#to compaare all three of the features
fig = px.scatter_3d(df, x='AGE', y='CHEST PAIN', z='SMOKING', color='LUNG_CANCER',
                    title='3D Scatter Plot of Age, Chest Pain and Smoking Colored by Cancer availablity',
                    labels={'AGE': 'AGE', 'CHEST-PAIN': 'CHEST PAIN', 'SMOKING': 'SMOKING'})

fig.update_layout(
    title={
        'text': '3D Scatter Plot of Age, Chest Pain and Smoking Colored by Cancer availablity',
        'font': {'size': 20, 'color': 'black', 'family': 'Arial'},#font type
        'x': 0.5,  # Center the title
        'xanchor': 'center',# Horizontal anchor for the title
        'yanchor': 'top'
    },
    width=1000,  # Set the width of the chart
    height=700   # Set the height of the chart
)

fig.show()


# #### According to the 3D scatter plot, smoking and chest pain at age 50 -80 may often be linked to Lungs Cancer. This graphic supports the study focus on lifestyle factors on lung cancer prognosis by highlighting the substantial association between smoking, age, chest pain and lungs cancer presence.

# In[21]:


import plotly.express as px

# Create the 3D scatter plot 
fig = px.scatter_3d(df, x='ALLERGY ', y='ALCOHOL CONSUMING', z='SMOKING', color='LUNG_CANCER',
                    title='3D Scatter Plot of Age, Chest Pain and Smoking Colored by Cancer availablity',
                    labels={'ALLERGY': 'ALLERGY', 'ALCOHOL CONSUMING': 'ALCOHOL CONSUMING', 'SMOKING': 'SMOKING'})

# Update layout to make the title bold, adjust the font size, and set the chart size
fig.update_layout(
    title={
        'text': '3D Scatter Plot of Allergy, Alcohol Consuming and Smoking Colored by Cancer availablity',
        'font': {'size': 20, 'color': 'black', 'family': 'Arial'},
        'x': 0.5,  # Center the title
        'xanchor': 'center',# Horizontal anchor for the title
        'yanchor': 'top'
    },
    width=1000,  # Set the width of the chart
    height=700   # Set the height of the chart
)

fig.show()


# In[22]:


# Drop the columns 'Gender' and 'Lung_cancer' for the correlation matrix
corr_df = df.drop(['GENDER', 'LUNG_CANCER'], axis=1)

# Calculate the correlation matrix
corr_matrix = corr_df.corr()

# Create a heatmap using Plotly
fig = go.Figure(data=go.Heatmap(
                   z=corr_matrix.values,# The correlation matrix values as the data for the heatmap
                   x=corr_matrix.columns,# The column names as the x-axis labels
                   y=corr_matrix.columns,# The column names as the y-axis labels
                   colorscale='Turbo',
                   zmin=-1, zmax=1))

# Add the correlation values on the heatmap
for i in range(len(corr_matrix.columns)):
    for j in range(len(corr_matrix.columns)):
        fig.add_annotation(#displays the correlation value inside the boxes
            go.layout.Annotation(
                text=str(np.round(corr_matrix.values[i][j], 2)),
                x=corr_matrix.columns[j],
                y=corr_matrix.columns[i],
                showarrow=False,
                font=dict(color='white' if abs(corr_matrix.values[i][j]) > 0.5 else 'black')
            )
        )

# Update layout to add title and labels
fig.update_layout(
    title='Correlation Matrix Heatmap',
    xaxis_title='Features',
    yaxis_title='Features',
    width=1000,
    height=800
)

fig.show()


# The heatmap displays the correlation matrix for a number of variables related to lung cancer.
# *Wheezing and Coughing* have a moderate positive correlation (0.37), suggesting a potential link between these symptoms.
# *Peer Pressure and Anxiety* are moderately correlated (0.57), indicating that peer pressure could be influencing anxiety levels.
# *Yellow Fingers and Anxiety* also show a moderate positive correlation (0.57), possibly pointing to a shared factor, like smoking, affecting both.
# Most other features show weak correlations with each other, suggesting that they are relatively independent in this dataset.

# # Modelling

# In[23]:


df.columns


# #### Convert Categorical Labels to Numeric Values

# In[24]:


# Convert Level Column to numbers using .replace()
#data preprocessing
df['LUNG_CANCER'].replace({'YES': 1, 'NO': 0}, inplace=True)


# In[25]:


df['LUNG_CANCER'].unique()#print in array the values 1,0 


# In[26]:


df.drop('GENDER', axis = 1, inplace=True)


# In[27]:


print(df.corr()['LUNG_CANCER'].abs().sort_values(ascending=False))


# In[28]:


X = df.drop(['LUNG_CANCER'],axis=1)# Drop the target variable ('LUNG_CANCER')


# In[29]:


X


# In[30]:


y = df['LUNG_CANCER']


# In[31]:


y


# In[32]:


# Splitting data into train and test set on a ratio of 80:20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


# #### Models to be used
# - Support Vector Machine
# - Logistic Regression
# - Ensemble Method (Voting Classifier - KNeighborsClassifier, Decision Tree, Random Forest Classifier)

# In[33]:


# Function for Training, Testing and Evaluating Model 

def model_performance(model):
# Fit the model to the training data and make predictions on the test data
    y_pred = model.fit(X_train, y_train).predict(X_test)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Confusion Matrix", "Metrics"))

    # Calculate the confusion matrix
    confusion = confusion_matrix(y_test, y_pred)

    # Calculate metrics
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')#equally distribution of weight
    recall    = recall_score(y_test, y_pred, average='weighted')
    f1        = f1_score(y_test, y_pred, average='weighted')
#set colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']
#shoes it performance metrics
    show_metrics = pd.DataFrame(data=[[accuracy, precision, recall, f1]])
    show_metrics = show_metrics.T

    # Add heatmap for the confusion matrix with annotations
    fig.add_trace(go.Heatmap(z=confusion,
                             x=["Yes (pred)", "No (pred)"],
                             y=["Yes (true)", "No (true)"],
                             xgap=2, ygap=2,
                             colorscale='Magma',#color of confusion matrix
                             showscale=False,
                             text=confusion,
                             texttemplate="%{text}",
                             textfont={"size":15},
                             hoverinfo='skip',
                             zmin=0, zmax=confusion.max(),
                             colorbar=dict(thickness=15, ticklen=3),
                             name='Confusion Matrix',
                             hoverongaps=False
                            ), row=1, col=1)

    # Add bar plot for the metrics
    fig.add_trace(go.Bar(x=show_metrics[0].values,
                         y=['Accuracy', 'Precision', 'Recall', 'F1_score'],
                         text=np.round_(show_metrics[0].values, 4),
                         textposition='auto', textfont=dict(color='black'),
                         orientation='h', opacity=1, marker=dict(
                             color=colors[:4],
                             line=dict(color='black', width=1.5))), row=1, col=2)

    # Update layout for better aesthetics
    fig.update_layout(title={'text': model.__class__.__name__,
                             'y':0.9,
                             'x':0.5,
                             'xanchor': 'center',
                             'yanchor': 'top'},
                      template='plotly_white',
                      height=600, width=1200)

    fig.show()


# In[34]:


random_state = 42
models = [SVC(random_state = random_state, probability = True),
          LogisticRegression(random_state = random_state)]


# In[35]:


for model in models:
    model_performance(model)


# #### Voting classifier

# In[36]:


from sklearn.ensemble import RandomForestClassifier, VotingClassifier


# In[37]:


clf1 = DecisionTreeClassifier(random_state=0)
clf2 = KNeighborsClassifier()
clf3 = RandomForestClassifier(n_estimators=100, random_state=42)


# In[38]:


eclf = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('gnb', clf3)], voting='hard')


# In[39]:


model_performance(eclf)


# In[40]:


# For Easy Comparison
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
# Define models
svm_model = SVC(random_state = random_state, probability = True)#svc
log_reg_model = LogisticRegression(random_state = random_state)#
voting_model = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('gnb', clf3)], voting='hard')
# Store models in a dictionary
models = {'SVM': svm_model, 'Logistic Regression': log_reg_model, 'Voting Classifier': voting_model}
# training, testing and evaluation
results = {}
#for loop to avoid repition of code
for model_name, model in models.items():
    print(f"Evaluating {model_name}...")

    # Train the model on the training data(X_train,y_train)
    model.fit(X_train, y_train)

    # Test the model
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Store results
    results[model_name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

# Display results in bar plot with labels
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
fig = go.Figure()

for metric in metrics:
    fig.add_trace(go.Bar(
        x=list(results.keys()),
        y=[results[model][metric] for model in results],
        name=metric.capitalize(),
        text=[f"{results[model][metric]:.3f}" for model in results],  # Add labels here
        textposition='auto'
    ))

fig.update_layout(
    title='Model Performance Metrics before Improvement',
    barmode='group',
    xaxis_title='Models',
    yaxis_title='Score',
    template='plotly_white'
)
fig.show()

# Display confusion matrices
for model_name, result in results.items():
    cm = result['confusion_matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Yes', 'No'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()


# ### Feature Selection using Principal Component Analysis (PCA)

# In[41]:


from sklearn.decomposition import PCA

# Apply PCA, retaining components that explain 95% of the variance
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)

# Display the amount of variance explained by each component

explained_variance = pca.explained_variance_ratio_
print(f"Explained variance by each component: {explained_variance}")
print(f"Number of components selected: {pca.n_components_}")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)


# In[42]:


#train,predict,evaluate performance
# Define models
svm_model = SVC(random_state = random_state, probability = True)
log_reg_model = LogisticRegression(random_state = random_state)
voting_model = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('gnb', clf3)], voting='hard')

models = {'SVM': svm_model, 'Logistic Regression': log_reg_model, 'Voting Classifier': voting_model}

# training, testing and evaluation
results = {}
for model_name, model in models.items():
    print(f"Evaluating {model_name}...")

    # Train the model to learn from 
    model.fit(X_train, y_train)

    # Test the model
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Store results
    results[model_name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

# Display results in bar plot with labels
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
fig = go.Figure()

for metric in metrics:
    fig.add_trace(go.Bar(
        x=list(results.keys()),
        y=[results[model][metric] for model in results],
        name=metric.capitalize(),
        text=[f"{results[model][metric]:.3f}" for model in results],  # Add labels here
        textposition='auto'
    ))

fig.update_layout(
    title='Model Performance Metrics after PCA',#title of the plot
    barmode='group',
    xaxis_title='Models',
    yaxis_title='Score',
    template='plotly_white'
)
fig.show()

# Display confusion matrices
for model_name, result in results.items():#tp,fp,fn,tn
    cm = result['confusion_matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Yes', 'No'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()


# ### Feature Importance/selection

# In[43]:


from sklearn.feature_selection import SelectKBest, f_classif

# If X is a DataFrame, skip this conversion
if isinstance(X, np.ndarray):
    X = pd.DataFrame(X)

# Apply SelectKBest with f_classif scoring function
bestfeatures = SelectKBest(score_func=f_classif, k='all')
fit = bestfeatures.fit(X, y)

# Get the scores for each feature
feature_scores = pd.DataFrame(fit.scores_, index=X.columns, columns=['Score'])

# Sort the features by score
feature_scores = feature_scores.sort_values(by='Score', ascending=False)
selected_feature_indices = bestfeatures.get_support(indices=True)  # Get the indices of selected features
selected_feature_names = X.columns[selected_feature_indices]

# Plot the scores
plt.figure(figsize=(10, 6))
plt.barh(feature_scores.index, feature_scores['Score'], color='skyblue')
plt.xlabel('Feature Scores')
plt.ylabel('Features')
plt.title('Feature Scores using SelectKBest')
plt.gca().invert_yaxis()  # To display the highest scores on top
plt.show()

# To select the top k features, you can set k to the number of top features you want
k = 10  # For example, to select the top 10 features
bestfeatures = SelectKBest(score_func=f_classif, k=k)
X_new = bestfeatures.fit_transform(X, y)

print("Shape of new features:", X_new.shape)


# In[44]:


[feature_scores['Score']]#calcualted based on ANOVA


# In[45]:


# Select features with scores >= 300
selection = feature_scores[feature_scores['Score'] >= 11].index.tolist()


# In[46]:


# Append 'Level' to the selection
selection.append('LUNG_CANCER')
# 'LUNG_CANCER' is the target variable that we want to include in the dataframe To be used fo
# Create a new dataframe with the selected features
new_df = df[selection]

# Display the first 5 rows of the new dataframe
new_df.head()


# In[47]:


#seperating the features from the target variable
X = new_df.drop(['LUNG_CANCER'],axis=1)
y = new_df['LUNG_CANCER']


# In[ ]:





# In[48]:


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[49]:


# Define models
svm_model = SVC(random_state = random_state, probability = True)
log_reg_model = LogisticRegression(random_state = random_state)
voting_model = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('gnb', clf3)], voting='hard')#MAJORITY CLASS
# Store models in a dictionary
models = {'SVM': svm_model, 'Logistic Regression': log_reg_model, 'Voting Classifier': voting_model}
# training, testing and evaluation
#store result in a dictionary 
results = {}
# Loop through each model
for model_name, model in models.items():
    print(f"Evaluating {model_name}...")

    # Train the model
    model.fit(X_train, y_train)

    # Test the model
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Store results
    results[model_name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

# Display results in bar plot with labels using a list
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
fig = go.Figure()

for metric in metrics:
    fig.add_trace(go.Bar(
        x=list(results.keys()),
        y=[results[model][metric] for model in results],
        name=metric.capitalize(),
        text=[f"{results[model][metric]:.3f}" for model in results],  # Add labels here
        textposition='auto'
    ))

fig.update_layout(
    title='Model Performance Metrics after Feature Selection using SelectKBest',
    barmode='group',
    xaxis_title='Models',
    yaxis_title='Score',
    template='plotly_white'
)
fig.show()
# Display confusion matrices in terms of TP,TN,FP,FN
for model_name, result in results.items():
    cm = result['confusion_matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Yes', 'No'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()


# In[50]:


# Scaling using StandardScaler (Using standard scaling ensures that all features contribute equally to the model, improving its performance and reliability
# Initialize the StandardScaler
#ensuring all features contributes
scaler = StandardScaler()#MEAN 0 , SD 1
# Fit and transform the columns
X = scaler.fit_transform(X)


# ## HyperParameter Tuning

# In[51]:


# Introducing GridSearch CV
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay


# Define parameter grids for each model
param_grid_svm = {
    'C': [0.1, 1, 10, 100], #TO controls OVERFITTING,; higher C can lead to overfitting
    'gamma': [1, 0.1, 0.01, 0.001],# helps to generalise well,sensivity
    'kernel': ['rbf', 'linear'] #LINEAR AND NON LINEAR RELATIONSHP 
}

param_grid_log_reg = {
    'C': [0.1, 1, 10, 100],
    'penalty': ['l1', 'l2'],#generalise well and prevent overfitting
    'solver': ['liblinear', 'saga']# small and large dataset 
}

param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance']# contribution (equally or the closet)
}

param_grid_dt = {
    'max_depth': [3, 5, 7, 9],# Maximum depth of the decision tree,generalise
    'min_samples_split': [2, 5, 10]
}

param_grid_rf = {
    'n_estimators': [50, 100, 150],# Number of trees in the random forest
    'max_features': ['auto', 'sqrt', 'log2'],
    'max_depth': [3, 5, 7, 9]
}

# Initialize models
svm = SVC(probability=True)
log_reg = LogisticRegression(max_iter=1000)
knn = KNeighborsClassifier()#capture local pattern
dt = DecisionTreeClassifier()#complex relationship
rf = RandomForestClassifier()#prevent overfitting, create more tree

# Perform GridSearchCV
#5 fold (4 for training),e
grid_svm = GridSearchCV(svm, param_grid_svm, cv=5, verbose=1, n_jobs=-1)
grid_log_reg = GridSearchCV(log_reg, param_grid_log_reg, cv=5, verbose=1, n_jobs=-1)
grid_knn = GridSearchCV(knn, param_grid_knn, cv=5, verbose=1, n_jobs=-1)
grid_dt = GridSearchCV(dt, param_grid_dt, cv=5, verbose=1, n_jobs=-1)
grid_rf = GridSearchCV(rf, param_grid_rf, cv=5, verbose=1, n_jobs=-1)

# Train models using grid search
grid_svm.fit(X_train, y_train)
grid_log_reg.fit(X_train, y_train)
grid_knn.fit(X_train, y_train)
grid_dt.fit(X_train, y_train)
grid_rf.fit(X_train, y_train)

# Get the best models
best_svm = grid_svm.best_estimator_
best_log_reg = grid_log_reg.best_estimator_
best_knn = grid_knn.best_estimator_
best_dt = grid_dt.best_estimator_
best_rf = grid_rf.best_estimator_

# Voting Classifier with best estimators
voting_model = VotingClassifier(estimators=[('knn', best_knn), ('dt', best_dt), ('rf', best_rf)], voting='soft')

# Perform cross-validation, training, testing, and evaluation
models = {'SVM': best_svm, 'Logistic Regression': best_log_reg,'Voting Classifier': voting_model}
results = {}

for model_name, model in models.items():
    print(f"Evaluating {model_name}...")
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"{model_name} Cross-Validation Accuracy: {cv_scores.mean()} ± {cv_scores.std()}")

    # Train the model
    model.fit(X_train, y_train)

    # Test the model
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Store results
    results[model_name] = {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

# Display results in bar plot with labels
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
fig = go.Figure()

for metric in metrics:
    fig.add_trace(go.Bar(
        x=list(results.keys()),
        y=[results[model][metric] for model in results],
        name=metric.capitalize(),
        text=[f"{results[model][metric]:.2f}" for model in results],  # Add labels here
        textposition='auto'
    ))
fig.update_layout(
    title='Model Performance Metrics after Gridsearch CV',
    barmode='group',
    xaxis_title='Models',
    yaxis_title='Score',
    template='plotly_white'
)
fig.show()

# Display confusion matrices
for model_name, result in results.items():
    cm = result['confusion_matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Yes', 'No'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()


# ## Implementing Explainable AI (XAI)

# To explain the models using Explainable AI (XAI), we can use popular libraries such as SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-Agnostic Explanations). SHAP and LIME help in interpreting the predictions made by machine learning models by showing the impact of each feature on the prediction.

# In[ ]:


# Install needed libraries
get_ipython().system('pip install lime')
get_ipython().system('pip install shap')
#Import the libraries
import shap
import lime
import lime.lime_tabular


# In[ ]:


# # XAI - SHAP

# best_svm.fit(X_train, y_train)
# best_log_reg.fit(X_train, y_train)
# voting_model.fit(X_train, y_train)

# # SHAP explanation
# explainer_svm = shap.KernelExplainer(best_svm.predict_proba, X_train)
# explainer_log_reg = shap.KernelExplainer(best_log_reg.predict_proba, X_train)
# explainer_voting = shap.KernelExplainer(voting_model.predict_proba, X_train)

# # Calculate SHAP values for test data
# shap_values_svm = explainer_svm.shap_values(X_test)
# shap_values_log_reg = explainer_log_reg.shap_values(X_test)
# shap_values_voting = explainer_voting.shap_values(X_test)


# In[ ]:


# Use a sample of the training data to speed up SHAP calculations
sample_X_train = shap.sample(X_train, 200)

# For SVM model
explainer_svm = shap.KernelExplainer(best_svm.predict_proba, sample_X_train)
shap_values_svm = explainer_svm.shap_values(X_test)

# SHAP summary plot for SVM
shap.summary_plot(shap_values_svm, X_test, feature_names=selected_feature_names)
plt.xlim(0.000000, 0.00010000)  # Set x-axis limits
plt.title('SHAP Summary Plot - SVM')
plt.show()

# For Logistic Regression
explainer_log_reg = shap.KernelExplainer(best_log_reg.predict_proba, sample_X_train)
shap_values_log_reg = explainer_log_reg.shap_values(X_test)

# SHAP summary plot for Logistic Regression
shap.summary_plot(shap_values_log_reg, X_test, feature_names=selected_feature_names)
plt.xlim(0.000000, 0.00010000)  # Set x-axis limits
plt.title('SHAP Summary Plot - Logistic Regression')
plt.show()

# For Voting Classifier
explainer_voting = shap.KernelExplainer(voting_model.predict_proba, sample_X_train)
shap_values_voting = explainer_voting.shap_values(X_test)

# SHAP summary plot for Voting Classifier
shap.summary_plot(shap_values_voting, X_test, feature_names=selected_feature_names)
plt.xlim(0.000000, 0.00010000)  # Set x-axis limits
plt.title('SHAP Summary Plot - Voting Classifier')
plt.show()


# In[ ]:


# # SHAP summary plot for SVM
# plt.figure(figsize=(10, 26))  # Changed figsize to a more reasonable size
# shap.summary_plot(shap_values_svm, X_test, feature_names=selected_feature_names)

# # Adjust layout
# plt.tight_layout()

# # Show plot
# plt.show()

# SHAP summary plot for SVM
#shap.summary_plot(shap_values_svm, X_test, feature_names=selected_feature_names,title='SHAP Summary Plot - SVM',plot_size=(20,30))



# In[ ]:


# XAI using LIME

# Instantiate LIME explainer
explainer = lime.lime_tabular.LimeTabularExplainer(X_train.values, feature_names=selected_feature_names, class_names=['Class 0', 'Class 1'], mode='classification')

# Choose a random instance from the test set
i = 10
X_instance = X_test.iloc[i]

# Explain prediction for SVM
exp_svm = explainer.explain_instance(X_instance.values, best_svm.predict_proba)
exp_svm.show_in_notebook()

# Explain prediction for Logistic Regression
exp_log_reg = explainer.explain_instance(X_instance.values, best_log_reg.predict_proba)
exp_log_reg.show_in_notebook()

# Explain prediction for the voting classifier
exp_voting = explainer.explain_instance(X_instance.values, voting_model.predict_proba)
exp_voting.show_in_notebook()


# In[ ]:





# # Summary of XAI Findings for Lungs Cancer Prediction
# Based on the three XAI Approaches above (SHAP, and LIME) for the three models (SVM, Logistic Regression, Voting Classifier), we can draw the following conclusions about the factors influencing lung cancer prediction:
# 
# 
# 
# 
# **Model-Specific Findings:**
# 
# 1. **SVM:** The SVM model highlights the importance of Age, Smoking and Fatigue in predicting lung cancer. The interactions between these features and others might also play a role.
# 
# 2. **Logistic Regression:** The Logistic Regression model emphasizes the influence of Age, Fatigue and smoking, on the predicted probabilities.
# 
# 3. **Voting Classifier:** The Voting Classifier, being an ensemble model, combines the strengths of its constituent models. It likely considers a broader range of factors and their interactions.
# 
# **Overall Conclusions:**
# 
# Age, Smoking,Fatigue and Yellow fingers are key features that influence lung cancer prediction.
# 
# The relationships between these features and the predicted probabilities are complex.
# 
# The choice of model might affect the specific emphasis placed on different features and their interactions.
# 
# Further analysis could provide deeper insights into the underlying mechanisms of lung cancer development and risk factors.
# 
# 
# It's important to note that these findings are based on the limited data and models provided. To draw more robust conclusions, a larger dataset with more diverse features and a broader range of models should be considered.
# 
# Additionally, domain-specific knowledge and expert validation are crucial for interpreting the results and translating them into practical applications.
# 

# In[ ]:





# In[ ]:




