# Parkinson's Disease Detection using Machine Learning

## Project Overview
This project uses complex vocal measurements to classify patients as healthy or having Parkinson's disease. 
It tests and compares four different Machine Learning algorithms to find the most accurate diagnostic model:
1) Logistic Regression
2) Support Vector Machine (SVM)
3) K-Nearest Neighbors (K-NN)
4) Random Forest


## The Dataset
The dataset used in this project is the **Oxford Parkinson's Disease Detection Dataset**. It contains 195 voice recordings from 31 distinct individuals.
* **Dataset:** https://archive.ics.uci.edu/dataset/174/parkinsons
* **Important:** You must download the `parkinsons.data` file and place it in the exact same folder as the Python script for the code to run


## Prerequisites & Installation
To run this project, you will need Python installed on your computer, along with a few standard Data Science libraries.

1. Open your terminal or command prompt.
2. Install the required libraries by running this command:
   pip install numpy pandas matplotlib seaborn scikit-learn


## How to Run the Code
Ensure both main.py and parkinsons.data are in the same folder.

Open your terminal and navigate to that folder.

Run the script using Python:
python main.py

**Note on Visualizations:** The script generates several visual dashboards (Pie charts, Confusion Matrices, and Feature Importance graphs). 
The code will pause when a graph pops up. You must close the graph window to allow the code to continue to the next step.


## Project Structure
main.py: The main execution script containing the AI training, testing, and visualization code.

parkinsons.data: The raw dataset containing the voice measurements.

README.md: This documentation file.


## Methodology & Scientific Rigor
**Data Leakage Prevention:** Standard data splitting allows AI to "cheat" by memorizing a patient's voice. This project uses GroupShuffleSplit (grouped by the patient's ID, the 'name' column) to strictly ensure the AI is tested on brand-new patients it has never heard before.

**The Models:** The script trains and tests four separate algorithms: Logistic Regression, Support Vector Machine (SVM), K-Nearest Neighbors (K-NN), and Random Forest.

**Global Configuration:** A central RANDOM_SEED variable is established at the top of the script. You can change this single variable to test the AI's performance against entirely different, randomized groups of patients.


## Expected Results
When you run the script, you will see the distribution of patients printed in the terminal. 
Then a window with a piechart that shows the distribution of the recordings which exist in the dataset will pop up. 
After closing the window with the piechart the results with the scores for all four models will appear in the terminal.
Finally a 2x2 visual Confusion Matrix and a Comparative Feature Importance dashboard will be generate in new windows.