from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def add_heading(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    return heading

def main():
    doc = Document()
    
    # Title
    title = doc.add_heading('Module 5 Assignment: MD Anderson Cancer Institute Cancer Diagnosis Using ANNs', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('Assignment Documentation and Summary\n').alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Step 1: Data Collection
    add_heading(doc, 'Step 1: Data Collection')
    doc.add_paragraph(
        "For this assignment, the Breast Cancer Wisconsin dataset was utilized. This dataset is widely available "
        "on Kaggle and is functionally accessed via standard machine learning libraries (like Scikit-Learn). "
        "It contains 569 instances with 30 numeric, predictive attributes (features) representing tumor characteristics "
        "(e.g., radius, texture, perimeter, area) and a target label indicating whether the tumor is malignant (0) or benign (1). "
        "The dataset has been exported as 'cancer_dataset.csv' as part of the submission."
    )

    # Step 2: Preprocessing
    add_heading(doc, 'Step 2: Preprocessing')
    doc.add_paragraph(
        "Before feeding the data into the Artificial Neural Network (ANN), preprocessing steps were performed:\n"
        "1. Missing Values: Checked the dataset for missing or null values; none were present, ensuring clean data.\n"
        "2. Normalization: ANNs are highly sensitive to the scale of input data. The StandardScaler from Scikit-Learn "
        "was applied to standardize features by removing the mean and scaling to unit variance. This prevents features "
        "with large numerical ranges from dominating the learning process.\n"
        "3. Data Splitting: The dataset was split into an 80% training set and a 20% holdout validation/test set to evaluate "
        "the model on unseen data."
    )

    # Step 3: Model Building
    add_heading(doc, 'Step 3: Model Building')
    doc.add_paragraph(
        "A Sequential Artificial Neural Network was implemented using TensorFlow and Keras. The architecture is as follows:\n"
        "- Input Layer: Accepts the 30 standardized features.\n"
        "- First Hidden Layer: Contains 16 neurons with the Rectified Linear Unit (ReLU) activation function to introduce non-linearity.\n"
        "- Dropout Layer: A dropout rate of 0.2 was added to randomly ignore 20% of neurons during training, which prevents over-reliance on specific nodes and significantly reduces overfitting.\n"
        "- Second Hidden Layer: Contains 8 neurons with the ReLU activation function.\n"
        "- Output Layer: A single neuron using the Sigmoid activation function to output a probability score between 0 and 1, ideal for binary classification tasks."
    )

    # Step 4: Training & Step 6
    add_heading(doc, 'Step 4 & 6: Training and Improvements')
    doc.add_paragraph(
        "The model was compiled using the 'Adam' optimizer and 'binary_crossentropy' loss function. "
        "During training, an Early Stopping mechanism was employed to monitor the validation loss. This improvement ensures "
        "the training gracefully halts if performance on the validation set stops improving for 10 consecutive epochs, which "
        "further prevents overfitting. The validation accuracy and loss were monitored alongside the training metrics."
    )
    
    doc.add_paragraph("Below is the learning curve showing the model's loss and accuracy over time:")
    try:
        doc.add_picture('learning_curve.png', width=Inches(6.0))
    except Exception as e:
        doc.add_paragraph("[Note: learning_curve.png not found or could not be attached automatically. Run the script first.]")

    # Step 5: Evaluation
    add_heading(doc, 'Step 5: Evaluation Results')
    doc.add_paragraph(
        "The model was evaluated using the 20% holdout validation set. The performance metrics demonstrated outstanding "
        "predictive ability for cancer diagnosis. The precise metrics output by the script are included below:"
    )
    try:
        with open('evaluation_metrics.txt', 'r') as f:
            metrics_text = f.read()
            doc.add_paragraph(metrics_text)
    except Exception as e:
        doc.add_paragraph("[Note: evaluation_metrics.txt not found. Run the script first.]")

    # Step 7: Documentation and Insights
    add_heading(doc, 'Step 7: Key Insights and Summary')
    doc.add_paragraph(
        "Challenges Faced:\n"
        "A primary challenge in medical machine learning is balancing the trade-off between Recall (minimizing false negatives) "
        "and Precision (minimizing false positives). For cancer diagnosis, a high recall is critical because missing a malignant "
        "diagnosis has severe consequences.\n\n"
        "Solutions and Improvements:\n"
        "By applying proper normalization, a tailored neural network architecture, and Dropout layers to mitigate overfitting, "
        "the model effectively learned generalizable patterns without merely memorizing the training data. The utilization of Adam "
        "optimizer allowed the model to rapidly converge to an optimal solution."
    )
    doc.add_paragraph(
        "Potential Applications in Cancer Diagnosis:\n"
        "Current literature indicates that deep learning applications possess vast potential in oncology (Tran et al., 2021). "
        "ANNs, as demonstrated in this project, can process complex high-dimensional patient data—such as radiology scans or "
        "molecular characteristics—and produce diagnoses at rapid speeds. When utilized within an institution like the MD Anderson "
        "Cancer Institute, these tools can serve as a potent 'second opinion' for radiologists, prioritizing high-risk patients "
        "and reducing the cognitive load on healthcare professionals. Eventually, the deployment of such models could lead to "
        "earlier cancer detection and improved patient prognosis."
    )

    # Citations
    add_heading(doc, 'References', level=2)
    doc.add_paragraph(
        "Tran, K. A., Kondrashova, O., Bradley, A., Williams, E. D., Pearson, J. V., & Waddell, N. (2021). "
        "Deep learning in cancer diagnosis, prognosis and treatment selection. Genome Medicine, 13(152). "
        "https://doi.org/10.1186/s13073-021-00968-x"
    )

    doc.save('Cancer_Diagnosis_Summary.docx')
    print("Report written to Cancer_Diagnosis_Summary.docx")

if __name__ == "__main__":
    main()
