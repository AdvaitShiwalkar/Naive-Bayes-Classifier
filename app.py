from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "uploads"
app.config['STATIC_FOLDER'] = "static"

os.makedirs("uploads", exist_ok=True)
os.makedirs("static", exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        target = request.form["target"]
        test_size = float(request.form["test_size"])
        model_name = request.form["model"]

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        df = pd.read_csv(filepath)

        X = df.drop(target, axis=1)
        y = df[target]

        X = pd.get_dummies(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        if model_name == "Gaussian":
            model = GaussianNB()
        elif model_name == "Multinomial":
            model = MultinomialNB()
        else:
            model = BernoulliNB()

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_acc = round(accuracy_score(y_train, train_pred), 3)
        test_acc = round(accuracy_score(y_test, test_pred), 3)

        # Confusion Matrix
        cm = confusion_matrix(y_test, test_pred)

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        plt.title("Confusion Matrix")

        img_name = f"{uuid.uuid4().hex}.png"
        img_path = os.path.join("static", img_name)
        plt.savefig(img_path)
        plt.close()

        return render_template(
            "result.html",
            train_acc=train_acc,
            test_acc=test_acc,
            img_name=img_name
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
     