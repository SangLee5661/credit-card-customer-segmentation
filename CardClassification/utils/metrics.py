from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

def evaluate_metrics(y_true, y_pred, average='weight', verbose=True):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average=average)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    if verbose:
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 Score ({average}): {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))
        print("Confusion Matrix:")
        print(cm)

    return {
        'accuracy': acc,
        'f1_score': f1,
        'report': report,
        'confusion_matrix': cm
    }
