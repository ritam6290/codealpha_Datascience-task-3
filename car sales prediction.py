import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os

# --- SETUP ---
DATA_PATH = r"C:\Users\ritam\Downloads\car data.csv"
IMG_DIR = "ml_images"
os.makedirs(IMG_DIR, exist_ok=True)


# ---------- MAIN APP ----------
class CarPriceApp(tk.Tk):
    """Main Tkinter App"""
    def __init__(self):
        super().__init__()
        self.title("🚗 Car Price Prediction App")
        self.geometry("1000x600")
        self.configure(bg="#f2f2f2")

        # Load dataset
        self.df = pd.read_csv(DATA_PATH)
        self.df_encoded = None
        self.model = None
        self.X_test = None
        self.y_test = None

        # --- Container for all pages ---
        container = tk.Frame(self, bg="#f2f2f2")
        container.pack(fill="both", expand=True)

        # Page order
        self.page_classes = [
            DataOverview, DataVisualization, FeatureEngineering,
            ModelTraining, ModelEvaluation, ActualVsPredicted, SamplePrediction
        ]

        self.frames = {}
        for F in self.page_classes:
            frame = F(container, self)
            self.frames[F] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame(DataOverview)

    def show_frame(self, frame_class):
        frame = self.frames[frame_class]
        frame.tkraise()


# ---------- NAVIGATION BAR ----------
class NavBar(tk.Frame):
    """Reusable navigation bar with Next and Previous buttons"""
    def __init__(self, parent, controller, current_page):
        super().__init__(parent, bg="#e0e0e0")
        self.controller = controller
        self.current_page = current_page

        idx = controller.page_classes.index(current_page)
        total_pages = len(controller.page_classes)

        # Previous Button
        if idx > 0:
            prev_page = controller.page_classes[idx - 1]
            ttk.Button(
                self, text="⬅ Previous",
                command=lambda: controller.show_frame(prev_page)
            ).pack(side="left", padx=20, pady=10)

        # Next Button
        if idx < total_pages - 1:
            next_page = controller.page_classes[idx + 1]
            ttk.Button(
                self, text="Next ➡",
                command=lambda: controller.show_frame(next_page)
            ).pack(side="right", padx=20, pady=10)


# ---------- PAGE 1: Data Overview ----------
class DataOverview(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="📊 Data Overview",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        df = controller.df
        text = f"Rows: {df.shape[0]}   |   Columns: {df.shape[1]}\n\nFeatures:\n"
        for col in df.columns:
            text += f"• {col}\n"

        txt = tk.Text(self, wrap="word", font=("Arial", 12),
                      height=20, bg="white", relief="flat")
        txt.insert("1.0", text)
        txt.config(state="disabled")
        txt.pack(padx=20, pady=20, fill="both", expand=True)

        NavBar(self, controller, DataOverview).pack(fill="x", side="bottom")


# ---------- PAGE 2: Visualization ----------
class DataVisualization(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="📈 Data Visualization",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        # Dropdown for feature selection
        tk.Label(
            self, text="Select Feature to Visualize:", bg="#f9f9f9", font=("Arial", 12, "bold")
        ).pack()

        self.selected_feature = tk.StringVar()
        available_features = [col for col in controller.df.columns if controller.df[col].dtype == "object"]

        if not available_features:
            tk.Label(
                self, text="⚠️ No categorical features to visualize!", fg="red", bg="#f9f9f9"
            ).pack(pady=40)
        else:
            self.selected_feature.set(available_features[0])
            feature_menu = ttk.OptionMenu(self, self.selected_feature, *available_features)
            feature_menu.pack(pady=10)

            ttk.Button(
                self, text="Generate Chart", command=self.plot_chart
            ).pack(pady=10)

        self.canvas_widget = None
        NavBar(self, controller, DataVisualization).pack(fill="x", side="bottom")

    def plot_chart(self):
        df = self.controller.df
        feature = self.selected_feature.get()

        if "Selling_Price" not in df.columns:
            tk.Label(self, text="Selling_Price column not found!", fg="red", bg="#f9f9f9").pack()
            return

        avg_price = df.groupby(feature)["Selling_Price"].mean()

        fig, ax = plt.subplots(figsize=(6, 4))
        avg_price.plot(kind="bar", color="#42A5F5", edgecolor="black", ax=ax)
        ax.set_title(f"Average Selling Price by {feature}", fontsize=14)
        ax.set_ylabel("Avg Price (Lakhs)")
        plt.tight_layout()

        if self.canvas_widget:
            self.canvas_widget.get_tk_widget().destroy()

        self.canvas_widget = FigureCanvasTkAgg(fig, master=self)
        self.canvas_widget.draw()
        self.canvas_widget.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=10)


# ---------- PAGE 3: Feature Engineering ----------
class FeatureEngineering(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="🧮 Feature Engineering",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        df = pd.get_dummies(controller.df, drop_first=True)
        controller.df_encoded = df

        text = "✅ Data encoded successfully!\n\nColumns:\n" + ", ".join(df.columns)
        txt = tk.Text(self, wrap="word", font=("Arial", 11),
                      bg="white", relief="flat", height=20)
        txt.insert("1.0", text)
        txt.config(state="disabled")
        txt.pack(fill="both", expand=True, padx=20, pady=20)

        NavBar(self, controller, FeatureEngineering).pack(fill="x", side="bottom")


# ---------- PAGE 4: Model Training ----------
class ModelTraining(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="🧠 Model Training",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        df = controller.df_encoded
        X = df.drop("Selling_Price", axis=1)
        y = df["Selling_Price"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)

        controller.model = model
        controller.X_test, controller.y_test = X_test, y_test

        result = f"✅ Model Trained Successfully!\n\nTrain Size: {len(X_train)}\nTest Size: {len(X_test)}"
        tk.Label(self, text=result, font=("Arial", 14), fg="green", bg="#f9f9f9").pack(pady=40)

        NavBar(self, controller, ModelTraining).pack(fill="x", side="bottom")


# ---------- PAGE 5: Model Evaluation ----------
class ModelEvaluation(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="📉 Model Evaluation",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        model = controller.model
        X_test, y_test = controller.X_test, controller.y_test
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mse = mean_squared_error(y_test, preds)

        result = f"R² Score: {r2:.3f}\nMean Squared Error: {mse:.3f}"
        tk.Label(self, text=result, font=("Arial", 16), fg="black", bg="#f9f9f9").pack(pady=60)

        NavBar(self, controller, ModelEvaluation).pack(fill="x", side="bottom")


# ---------- PAGE 6: Actual vs Predicted ----------
class ActualVsPredicted(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="📍 Actual vs Predicted",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        model = controller.model
        X_test, y_test = controller.X_test, controller.y_test
        preds = model.predict(X_test)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_test, preds, color="#1E88E5", alpha=0.6)
        ax.plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()], "r--", lw=2)
        ax.set_xlabel("Actual Price (Lakhs)")
        ax.set_ylabel("Predicted Price (Lakhs)")
        ax.set_title("Actual vs Predicted")
        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=10)

        NavBar(self, controller, ActualVsPredicted).pack(fill="x", side="bottom")


# ---------- PAGE 7: Sample Predictions ----------
class SamplePrediction(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#f9f9f9")
        self.controller = controller

        tk.Label(
            self, text="🔍 Sample Predictions",
            font=("Arial", 22, "bold"), fg="#0B5394", bg="#f9f9f9"
        ).pack(pady=20)

        model = controller.model
        X_test, y_test = controller.X_test, controller.y_test
        preds = model.predict(X_test.iloc[:5])

        text = "Predicted vs Actual (First 5 Samples)\n\n"
        for i in range(5):
            text += f"Predicted: {preds[i]:.2f} | Actual: {y_test.iloc[i]:.2f}\n"

        tk.Label(self, text=text, font=("Arial", 14),
                 justify="left", bg="#f9f9f9").pack(padx=20, pady=30)

        NavBar(self, controller, SamplePrediction).pack(fill="x", side="bottom")


# ---------- RUN APP ----------
if __name__ == "__main__":
    app = CarPriceApp()
    app.mainloop()
