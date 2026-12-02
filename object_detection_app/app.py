
import sys
import gc
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    ssdlite320_mobilenet_v3_large,
)

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QDoubleValidator
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QFormLayout,
    QGroupBox,
)

from eigencam import eigencam_overlay, yolo_region
from gradcam import DetectionGradCAM
from soil import predict_soil


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent

WEIGHTS = {
    "YOLOv8n": (
        PROJECT / "experiments/YOLOv8/training/"
        "yolov8n/weights/best.pt"
    ),
    "YOLO11n": (
        PROJECT / "experiments/YOLOv11/training/"
        "yolo11n/weights/best.pt"
    ),
    "SSD-MobileNetV3": (
        PROJECT / "experiments/SSDLite320_MobileNetV3/"
        "results/best_model.pth"
    ),
    "Faster R-CNN": (
        PROJECT / "experiments/FasterRCNN_ResNet50_FPN/"
        "checkpoints/best_model.pth"
    ),
}

CLASS_NAMES = [
    "cattle",
    "caterpillar",
    "grasshopper",
    "locust",
]

MODEL_OPTIONS = [
    "YOLOv8n",
    "YOLO11n",
    "SSD-MobileNetV3",
    "Faster R-CNN",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DETECTION_THRESHOLD = 0.25
FRCNN_IMAGE_SIZE = 512
EXPLAIN_EVERY = 10

YOLO_MODELS = ["YOLOv8n", "YOLO11n"]
TORCHVISION_MODELS = ["SSD-MobileNetV3", "Faster R-CNN"]
EXPLAIN_MODELS = YOLO_MODELS + TORCHVISION_MODELS


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def explain_method(base_name):
    return "EigenCAM" if base_name in YOLO_MODELS else "Grad-CAM"


def draw_detections(image, boxes, scores, classes):
    """Draw boxes and labels in place on a BGR image."""

    for box, score, cls in zip(boxes, scores, classes):

        x1, y1, x2, y2 = map(int, box)
        class_name = CLASS_NAMES[int(cls)]
        label = f"{class_name}  {score:.2f}"
        color = (70, 210, 120)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        text_size = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2,
        )[0]

        cv2.rectangle(
            image,
            (x1, y1 - text_size[1] - 10),
            (x1 + text_size[0] + 6, y1),
            color,
            -1,
        )

        cv2.putText(
            image,
            label,
            (x1 + 3, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
        )


# ============================================================
# MODEL MANAGER
# ============================================================

class ModelManager:

    def __init__(self):

        self.detectors = {}
        self.active_model = None

        self.hooks = []
        self.activation = None
        self._warned = False

        self.gradcam = None

    def unload_models(self):

        for handle in self.hooks:
            handle.remove()

        self.hooks.clear()
        self.activation = None
        self._warned = False

        if self.gradcam is not None:
            self.gradcam.remove()
            self.gradcam = None

        for model in self.detectors.values():

            if isinstance(model, YOLO):
                try:
                    model.model.cpu()
                except Exception:
                    pass
            else:
                try:
                    model.cpu()
                except Exception:
                    pass

        self.detectors.clear()
        self.active_model = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print("Previous models unloaded.")

    def load_selected_model(self, selected_model):

        if self.active_model == selected_model:
            print(f"{selected_model} is already loaded.")
            return

        self.unload_models()
        self.get_base_model(selected_model)

        self.active_model = selected_model
        print(f"{selected_model} is ready.")

    def get_base_model(self, model_name):

        if model_name in self.detectors:
            return self.detectors[model_name]

        path = WEIGHTS[model_name]

        if not path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found:\n{path}"
            )

        print(f"Loading {model_name}...")

        if model_name in YOLO_MODELS:

            model = YOLO(str(path))

        elif model_name == "Faster R-CNN":

            model = fasterrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                num_classes=5,
                min_size=FRCNN_IMAGE_SIZE,
                max_size=FRCNN_IMAGE_SIZE,
            )

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.to(DEVICE)
            model.eval()

            del checkpoint

            self.gradcam = DetectionGradCAM(
                model.backbone.body.layer4,
                model.transform,
            )

        elif model_name == "SSD-MobileNetV3":

            model = ssdlite320_mobilenet_v3_large(
                weights=None,
                weights_backbone=None,
                num_classes=5,
            )

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.to(DEVICE)
            model.eval()

            del checkpoint

            self.gradcam = DetectionGradCAM(
                model.backbone.features[0],
                model.transform,
            )

        else:
            raise ValueError("Unknown model.")

        if model_name in YOLO_MODELS:

            def hook(module, inputs, output):

                out = output if torch.is_tensor(output) else output[0]
                self.activation = out.detach()

            self.hooks.append(
                model.model.model[-2].register_forward_hook(hook)
            )

        self.detectors[model_name] = model

        print(f"{model_name} loaded successfully.")

        return model

    def detect(self, frame, selected_model, explain=False):
        """
        Returns (annotated_frame, explanation_image_or_None).
        """

        if self.active_model != selected_model:
            raise RuntimeError(
                "Selected model is not loaded. "
                "Please load the model first."
            )

        model = self.get_base_model(selected_model)

        height, width = frame.shape[:2]

        boxes = []
        scores = []
        classes = []
        cam_img = None

        self.activation = None

        # ----------------------------------------------------
        # YOLO
        # ----------------------------------------------------

        if selected_model in YOLO_MODELS:

            results = model.predict(
                source=frame,
                conf=DETECTION_THRESHOLD,
                verbose=False,
                device=0 if torch.cuda.is_available() else "cpu",
            )

            result = results[0]

            if result.boxes is not None:

                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()

                classes = (
                    result.boxes.cls.cpu().numpy().astype(int)
                )

        # ----------------------------------------------------
        # FASTER R-CNN / SSD
        # ----------------------------------------------------

        else:

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            tensor = (
                torch.from_numpy(rgb)
                .permute(2, 0, 1)
                .float() / 255.0
            )

            explain_tv = explain and self.gradcam is not None

            if explain_tv:

                self.gradcam.enabled = True

                try:
                    with torch.enable_grad():
                        result = model([
                            tensor.to(DEVICE)
                        ])[0]

                finally:
                    self.gradcam.enabled = False

            else:

                with torch.inference_mode():
                    result = model([
                        tensor.to(DEVICE)
                    ])[0]

            raw_boxes = result["boxes"].detach().cpu().numpy()
            raw_scores = result["scores"].detach().cpu().numpy()
            raw_classes = result["labels"].detach().cpu().numpy()

            # Torchvision class IDs are 1-4.
            # Convert them to 0-3.

            keep = raw_scores >= DETECTION_THRESHOLD

            boxes = raw_boxes[keep]
            scores = raw_scores[keep]
            classes = raw_classes[keep] - 1

            if explain_tv:

                try:
                    keep_t = torch.from_numpy(keep).to(
                        result["scores"].device
                    )

                    cam_img = self.gradcam.explain(
                        result["scores"][keep_t],
                        frame,
                    )

                except Exception:
                    traceback.print_exc()

            del result

        boxes = np.asarray(boxes).reshape(-1, 4)
        scores = np.asarray(scores).reshape(-1)

        classes = (
            np.asarray(classes).reshape(-1).astype(int)
        )

        # ----------------------------------------------------
        # REMOVE INVALID CLASS IDS
        # ----------------------------------------------------

        valid = (
            (classes >= 0)
            & (classes < len(CLASS_NAMES))
        )

        boxes = boxes[valid]
        scores = scores[valid]
        classes = classes[valid]

        # ----------------------------------------------------
        # DRAW RESULTS
        # ----------------------------------------------------

        output = frame.copy()

        draw_detections(output, boxes, scores, classes)

        # ----------------------------------------------------
        # EIGENCAM
        # ----------------------------------------------------

        if explain and selected_model in YOLO_MODELS:

            if self.activation is None:

                if not self._warned:
                    print(
                        "Warning: no activation captured. "
                        "The forward hook did not fire."
                    )
                    self._warned = True

            else:

                try:

                    imgsz = model.overrides.get("imgsz", 640)

                    if isinstance(imgsz, (list, tuple)):
                        imgsz = max(imgsz)

                    cam_img = eigencam_overlay(
                        self.activation,
                        frame,
                        yolo_region(height, width, int(imgsz)),
                        boxes=boxes,
                    )

                except Exception:
                    traceback.print_exc()

        # Keep bounding boxes visible in the explanation image.

        if cam_img is not None:

            cam_bgr = cv2.cvtColor(
                cam_img,
                cv2.COLOR_RGB2BGR,
            )

            draw_detections(
                cam_bgr,
                boxes,
                scores,
                classes,
            )

            cam_img = cv2.cvtColor(
                cam_bgr,
                cv2.COLOR_BGR2RGB,
            )

        self.activation = None

        return output, cam_img


# ============================================================
# WORKER THREAD
# ============================================================

class DetectionWorker(QThread):

    frame_ready = Signal(QImage)
    explain_ready = Signal(object)
    finished_message = Signal(str)
    error_message = Signal(str)

    def __init__(
        self,
        source,
        selected_model,
        manager,
        output_path=None,
        explain=False,
    ):

        super().__init__()

        self.source = source
        self.selected_model = selected_model
        self.output_path = output_path
        self.explain = explain
        self.running = True

        self.manager = manager

    def stop(self):
        self.running = False

    def frame_to_qimage(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = rgb.shape

        image = QImage(
            rgb.data,
            w,
            h,
            ch * w,
            QImage.Format.Format_RGB888,
        )

        return image.copy()

    def run(self):

        capture = None
        writer = None

        try:

            # ------------------------------------------------
            # SINGLE IMAGE
            # ------------------------------------------------

            if isinstance(self.source, str) and self.source.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            ):

                frame = cv2.imread(self.source)

                if frame is None:
                    raise ValueError("Could not open image.")

                output, cam = self.manager.detect(
                    frame,
                    self.selected_model,
                    self.explain,
                )

                self.frame_ready.emit(
                    self.frame_to_qimage(output)
                )

                if self.explain:
                    self.explain_ready.emit(cam)

                self.finished_message.emit(
                    "Image detection completed."
                )

                return

            # ------------------------------------------------
            # VIDEO / WEBCAM
            # ------------------------------------------------

            capture = cv2.VideoCapture(self.source)

            if not capture.isOpened():
                raise ValueError(
                    "Could not open video or webcam."
                )

            is_video = isinstance(self.source, str)

            fps = capture.get(cv2.CAP_PROP_FPS)

            if fps <= 0 or fps > 120:
                fps = 25.0

            if is_video and self.output_path:

                width = int(
                    capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                writer = cv2.VideoWriter(
                    self.output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )

                if not writer.isOpened():
                    raise ValueError(
                        "Could not create output video."
                    )

            frame_idx = 0

            while self.running:

                ret, frame = capture.read()

                if not ret:
                    break

                do_explain = (
                    self.explain
                    and frame_idx % EXPLAIN_EVERY == 0
                )

                frame_idx += 1

                output, cam = self.manager.detect(
                    frame,
                    self.selected_model,
                    do_explain,
                )

                if writer is not None:
                    writer.write(output)

                self.frame_ready.emit(
                    self.frame_to_qimage(output)
                )

                if do_explain:
                    self.explain_ready.emit(cam)

                del frame
                del output

            if is_video:

                self.finished_message.emit(
                    f"Video processing completed.\n"
                    f"Saved to:\n{self.output_path}"
                )

            else:

                self.finished_message.emit(
                    "Webcam stopped."
                )

        except Exception as e:
            self.error_message.emit(str(e))

        finally:

            if capture is not None:
                capture.release()

            if writer is not None:
                writer.release()

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ============================================================
# MAIN WINDOW
# ============================================================

class DetectionApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "Integrated Livestock, Pest, and Soil Monitoring System"
        )

        # Wider window: existing UI + new soil panel.
        self.setMinimumSize(1650, 750)
        self.resize(1750, 850)

        self.worker = None
        self.current_image = None
        self.current_cam = None

        self.save_dir = str(Path.home())
        self.current_mode = None

        self.manager = ModelManager()

        # Soil input widgets.
        self.soil_inputs = {}
        self.soil_result_labels = {}

        self.init_ui()

    # --------------------------------------------------------
    # USER INTERFACE
    # --------------------------------------------------------

    def init_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        # Outer layout: existing application on the left,
        # new Soil Analysis panel on the right.
        outer_layout = QHBoxLayout(central)

        outer_layout.setContentsMargins(20, 20, 20, 20)
        outer_layout.setSpacing(18)

        # ====================================================
        # EXISTING UI - LEFT SIDE
        # ====================================================

        left_panel = QWidget()

        main_layout = QVBoxLayout(left_panel)

        main_layout.setContentsMargins(5, 0, 5, 0)
        main_layout.setSpacing(15)

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        title = QLabel(
            "Integrated Livestock, Pest, and Soil Monitoring System"
        )

        title.setObjectName("title")

        subtitle = QLabel(
            "afia [22201065] | tasnim [22201062] | shahtaz [22201069]"
        )

        subtitle.setObjectName("subtitle")

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        # ----------------------------------------------------
        # MODEL SELECTION
        # ----------------------------------------------------

        controls = QHBoxLayout()

        model_label = QLabel("Detection Model")

        self.model_combo = QComboBox()
        self.model_combo.addItems(MODEL_OPTIONS)

        controls.addWidget(model_label)
        controls.addWidget(self.model_combo, 1)

        self.load_button = QPushButton("Load Model")
        self.load_button.clicked.connect(self.load_model)

        controls.addWidget(self.load_button)
        controls.addSpacing(20)

        mode_label = QLabel("Input")

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Photo",
            "Video",
            "Webcam",
        ])

        controls.addWidget(mode_label)
        controls.addWidget(self.mode_combo, 1)
        controls.addSpacing(20)

        self.explain_check = QCheckBox(
            "Show explainability"
        )

        controls.addWidget(self.explain_check)

        main_layout.addLayout(controls)

        # ----------------------------------------------------
        # PREVIEW + EXPLAINABILITY PANEL
        # ----------------------------------------------------

        self.preview = QLabel(
            "Select an input source to begin detection"
        )

        self.preview.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.preview.setObjectName("preview")

        self.cam_label = QLabel()
        self.cam_label.setObjectName("preview")

        self.cam_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        for panel in (self.preview, self.cam_label):

            panel.setMinimumSize(420, 400)

            panel.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Ignored,
            )

        self.preview_caption = QLabel("Detection")
        self.preview_caption.setObjectName("caption")

        self.cam_caption = QLabel("Explainability")
        self.cam_caption.setObjectName("caption")

        left_col = QVBoxLayout()
        left_col.addWidget(self.preview_caption)
        left_col.addWidget(self.preview, 1)

        right_col = QVBoxLayout()
        right_col.addWidget(self.cam_caption)
        right_col.addWidget(self.cam_label, 1)

        content_row = QHBoxLayout()
        content_row.setSpacing(15)

        content_row.addLayout(left_col, 1)
        content_row.addLayout(right_col, 1)

        main_layout.addLayout(content_row, 1)

        # ----------------------------------------------------
        # BUTTONS
        # ----------------------------------------------------

        buttons = QHBoxLayout()

        self.open_button = QPushButton("Open File")
        self.open_button.clicked.connect(self.open_file)

        self.start_button = QPushButton("Start Webcam")
        self.start_button.clicked.connect(self.start_webcam)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)

        self.save_button = QPushButton("Save Result")
        self.save_button.clicked.connect(self.save_result)
        self.save_button.setEnabled(False)

        buttons.addWidget(self.open_button)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch()
        buttons.addWidget(self.save_button)

        main_layout.addLayout(buttons)

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        self.status = QLabel(
            f"Ready | Device: {DEVICE} | No model loaded"
        )

        self.status.setObjectName("status")

        main_layout.addWidget(self.status)

        # ----------------------------------------------------
        # MODE CONTROL
        # ----------------------------------------------------

        self.mode_combo.currentTextChanged.connect(
            self.update_mode
        )

        self.model_combo.currentTextChanged.connect(
            lambda _: self.reset_explanations()
        )

        self.update_mode()
        self.reset_explanations()

        # Keep the existing application as the left section.
        outer_layout.addWidget(left_panel, 1)

        # ====================================================
        # NEW SOIL ANALYSIS PANEL - RIGHT SIDE
        # ====================================================

        soil_panel = self.create_soil_panel()

        outer_layout.addWidget(soil_panel, 0)

        self.apply_style()

    # --------------------------------------------------------
    # SOIL ANALYSIS PANEL
    # --------------------------------------------------------

    def create_soil_panel(self):

        panel = QGroupBox("Soil Analysis")

        panel.setObjectName("soilPanel")
        panel.setMinimumWidth(310)
        panel.setMaximumWidth(360)

        layout = QVBoxLayout(panel)

        layout.setContentsMargins(15, 20, 15, 15)
        layout.setSpacing(12)

        description = QLabel(
            "Enter the eight sensor readings to predict soil properties."
        )

        description.setWordWrap(True)
        description.setObjectName("soilDescription")

        layout.addWidget(description)

        # ----------------------------------------------------
        # SENSOR INPUTS
        # ----------------------------------------------------

        input_group = QGroupBox("Sensor Readings")
        input_layout = QFormLayout(input_group)

        input_layout.setSpacing(9)
        input_layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft
        )

        sensor_fields = [
            ("Temperature (℃)", "Temperature"),
            ("Humidity (%)", "Humidity"),
            ("Conductivity (µS/cm)", "Conductivity"),
            ("pH", "PH"),
            ("Nitrogen (mg/kg)", "N"),
            ("Phosphorus (mg/kg)", "P"),
            ("Potassium (mg/kg)", "K"),
            ("Fertility (mg/kg)", "Fertility"),
        ]

        for label_text, key in sensor_fields:

            line_edit = QLineEdit()

            line_edit.setPlaceholderText("Enter value")

            line_edit.setValidator(
                QDoubleValidator(
                    -1000000.0,
                    1000000.0,
                    6,
                    line_edit,
                )
            )

            line_edit.setClearButtonEnabled(True)

            self.soil_inputs[key] = line_edit

            input_layout.addRow(
                label_text,
                line_edit,
            )

        layout.addWidget(input_group)

        # ----------------------------------------------------
        # PREDICT BUTTON
        # ----------------------------------------------------

        self.predict_soil_button = QPushButton(
            "Predict Soil"
        )

        self.predict_soil_button.setObjectName(
            "predictSoilButton"
        )

        self.predict_soil_button.clicked.connect(
            self.run_soil_prediction
        )

        layout.addWidget(self.predict_soil_button)

        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        result_group = QGroupBox("Prediction Results")
        result_layout = QVBoxLayout(result_group)

        result_layout.setSpacing(12)

        result_items = [
            ("SQI Class", "SQI_Class"),
            ("pH Class", "PH_Class"),
            ("Soil Condition", "Soil_Condition"),
        ]

        for display_name, key in result_items:

            item_layout = QVBoxLayout()

            name_label = QLabel(display_name)
            name_label.setObjectName("soilResultTitle")

            value_label = QLabel("Not predicted yet")
            value_label.setObjectName("soilResultValue")

            value_label.setWordWrap(True)

            self.soil_result_labels[key] = value_label

            item_layout.addWidget(name_label)
            item_layout.addWidget(value_label)

            result_layout.addLayout(item_layout)

        layout.addWidget(result_group)

        # ----------------------------------------------------
        # CLEAR BUTTON
        # ----------------------------------------------------

        self.clear_soil_button = QPushButton(
            "Clear Inputs and Results"
        )

        self.clear_soil_button.clicked.connect(
            self.clear_soil_data
        )

        layout.addWidget(self.clear_soil_button)

        layout.addStretch()

        return panel

    # --------------------------------------------------------
    # SOIL PREDICTION
    # --------------------------------------------------------

    def run_soil_prediction(self):

        try:

            sensor_data = {}

            # Read and validate all eight sensor inputs.
            for key, widget in self.soil_inputs.items():

                value_text = widget.text().strip()

                if not value_text:

                    raise ValueError(
                        f"Please enter a value for {key}."
                    )

                try:
                    sensor_data[key] = float(value_text)

                except ValueError:
                    raise ValueError(
                        f"Invalid numeric value for {key}."
                    )

            # Map GUI field names to the exact names expected by soil.py.
            model_input = {
                "Temperature (℃)": sensor_data["Temperature"],
                "humidity(%)": sensor_data["Humidity"],
                "conductivity(us/cm)": sensor_data["Conductivity"],
                "PH": sensor_data["PH"],
                "N(mg/kg)": sensor_data["N"],
                "P(mg/kg)": sensor_data["P"],
                "K(mg/kg)": sensor_data["K"],
                "Fertility(mg/kg)": sensor_data["Fertility"],
            }

            # Call the three trained Random Forest models.
            results = predict_soil(model_input)

            # Display predicted classes and probabilities.
            display_names = {
                "SQI_Class": "SQI Class",
                "PH_Class": "pH Class",
                "Soil_Condition": "Soil Condition",
            }

            for key, result in results.items():

                predicted_class = result["class"]

                probability = result["probability"] * 100

                self.soil_result_labels[key].setText(
                    f"{predicted_class}  |  {probability:.2f}%"
                )

            QMessageBox.information(
                self,
                "Soil Prediction Completed",
                "All three soil predictions were generated successfully.",
            )

        except Exception as e:

            QMessageBox.warning(
                self,
                "Soil Prediction Error",
                str(e),
            )

    # --------------------------------------------------------
    # CLEAR SOIL INPUTS
    # --------------------------------------------------------

    def clear_soil_data(self):

        for widget in self.soil_inputs.values():
            widget.clear()

        for label in self.soil_result_labels.values():
            label.setText("Not predicted yet")

    # --------------------------------------------------------
    # DARK THEME
    # --------------------------------------------------------

    def apply_style(self):

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #15191f;
                color: #e8edf2;
                font-family: Segoe UI;
                font-size: 13px;
            }

            QLabel#title {
                font-size: 25px;
                font-weight: bold;
                color: #ffffff;
            }

            QLabel#subtitle {
                color: #9da8b5;
                font-size: 13px;
                padding-bottom: 8px;
            }

            QLabel#preview {
                background-color: #202731;
                border: 1px solid #35414f;
                border-radius: 10px;
                color: #9da8b5;
                padding: 10px;
            }

            QLabel#caption {
                color: #9da8b5;
                font-weight: bold;
                padding-left: 2px;
            }

            QLabel#status {
                color: #9da8b5;
                padding-top: 5px;
            }

            QComboBox {
                background-color: #252e39;
                border: 1px solid #3b4857;
                border-radius: 6px;
                padding: 9px;
                min-width: 150px;
            }

            QComboBox QAbstractItemView {
                background-color: #252e39;
                selection-background-color: #3478c5;
            }

            QPushButton {
                background-color: #2d3947;
                border: none;
                border-radius: 6px;
                padding: 11px 18px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #40536a;
            }

            QPushButton:disabled {
                background-color: #252a31;
                color: #69727d;
            }

            QGroupBox {
                border: 1px solid #35414f;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px 8px 8px 8px;
                font-weight: bold;
                color: #e8edf2;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }

            QGroupBox#soilPanel {
                background-color: #1b222b;
                border: 1px solid #35414f;
            }

            QLabel#soilDescription {
                color: #9da8b5;
                font-size: 12px;
            }

            QLineEdit {
                background-color: #252e39;
                border: 1px solid #3b4857;
                border-radius: 5px;
                padding: 7px;
                color: #ffffff;
                min-width: 105px;
            }

            QLineEdit:focus {
                border: 1px solid #3478c5;
            }

            QLabel#soilResultTitle {
                color: #9da8b5;
                font-size: 12px;
                font-weight: normal;
            }

            QLabel#soilResultValue {
                background-color: #252e39;
                border: 1px solid #35414f;
                border-radius: 5px;
                padding: 9px;
                color: #ffffff;
                font-weight: bold;
            }

            QPushButton#predictSoilButton {
                background-color: #26734d;
                padding: 12px;
            }

            QPushButton#predictSoilButton:hover {
                background-color: #328d60;
            }
        """)

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    def load_model(self):

        if self.worker is not None and self.worker.isRunning():

            QMessageBox.warning(
                self,
                "Busy",
                "Stop the current detection before changing models.",
            )

            return

        selected_model = self.model_combo.currentText()

        self.load_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.start_button.setEnabled(False)

        self.status.setText(
            f"Loading {selected_model}..."
        )

        QApplication.processEvents()

        try:

            self.manager.load_selected_model(
                selected_model
            )

            self.reset_explanations()

            self.status.setText(
                f"Loaded: {selected_model}"
            )

            QMessageBox.information(
                self,
                "Model Loaded",
                f"{selected_model} is ready for detection.",
            )

        except Exception as e:

            self.status.setText(
                "Model loading failed."
            )

            QMessageBox.critical(
                self,
                "Loading Error",
                str(e),
            )

        finally:

            self.load_button.setEnabled(True)

            self.open_button.setEnabled(
                self.mode_combo.currentText()
                in ["Photo", "Video"]
            )

            self.start_button.setEnabled(
                self.mode_combo.currentText() == "Webcam"
            )

    # --------------------------------------------------------
    # INPUT MODE
    # --------------------------------------------------------

    def update_mode(self):

        mode = self.mode_combo.currentText()

        self.open_button.setVisible(
            mode in ["Photo", "Video"]
        )

        self.start_button.setVisible(
            mode == "Webcam"
        )

    # --------------------------------------------------------
    # FILE SELECTION
    # --------------------------------------------------------

    def open_file(self):

        mode = self.mode_combo.currentText()

        if mode == "Photo":

            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Image",
                "",
                "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
            )

            if not file_path:
                return

            output_path = None

        else:

            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Video",
                "",
                "Videos (*.mp4 *.avi *.mov *.mkv)",
            )

            if not file_path:
                return

            output_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Processed Video",
                "detected_video.mp4",
                "MP4 Video (*.mp4)",
            )

            if not output_path:
                return

            if not output_path.lower().endswith(".mp4"):
                output_path += ".mp4"

        self.current_mode = mode

        self.start_detection(
            file_path,
            output_path,
        )

    # --------------------------------------------------------
    # WEBCAM
    # --------------------------------------------------------

    def start_webcam(self):

        self.current_mode = "Webcam"

        self.start_detection(0)

    # --------------------------------------------------------
    # START DETECTION
    # --------------------------------------------------------

    def start_detection(
        self,
        source,
        output_path=None,
    ):

        if self.worker is not None and self.worker.isRunning():

            QMessageBox.warning(
                self,
                "Busy",
                "A detection process is already running.",
            )

            return

        selected_model = self.model_combo.currentText()

        if self.manager.active_model != selected_model:

            QMessageBox.warning(
                self,
                "Model Not Loaded",
                "Please click Load Model before starting detection.",
            )

            return

        self.status.setText(
            f"Running {selected_model}..."
        )

        self.open_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.load_button.setEnabled(False)

        self.stop_button.setEnabled(True)
        self.save_button.setEnabled(False)

        self.current_image = None

        self.reset_explanations()

        self.worker = DetectionWorker(
            source,
            selected_model,
            self.manager,
            output_path,
            explain=(
                self.explain_check.isChecked()
                and self.supports_explain()
            ),
        )

        self.worker.frame_ready.connect(
            self.update_preview
        )

        self.worker.explain_ready.connect(
            self.update_explanations
        )

        self.worker.finished_message.connect(
            self.detection_finished
        )

        self.worker.error_message.connect(
            self.detection_error
        )

        self.worker.start()

    # --------------------------------------------------------
    # UPDATE PREVIEW
    # --------------------------------------------------------

    def show_in_label(self, label, image):

        label.setPixmap(
            QPixmap.fromImage(image).scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def update_preview(self, image):

        self.current_image = image

        self.show_in_label(
            self.preview,
            image,
        )

        self.save_button.setEnabled(True)

        self.status.setText(
            "Detection running..."
        )

    # --------------------------------------------------------
    # EXPLAINABILITY PANEL
    # --------------------------------------------------------

    def base_model_name(self):

        return self.model_combo.currentText()

    def supports_explain(self):

        return self.base_model_name() in EXPLAIN_MODELS

    def reset_explanations(self):

        method = explain_method(
            self.base_model_name()
        )

        self.current_cam = None

        self.cam_caption.setText(
            f"Explainability ({method})"
        )

        self.cam_label.clear()

        self.cam_label.setText(
            f"{method}\n(enable 'Show explainability')"
        )

    def update_explanations(self, cam):

        if cam is None:

            self.current_cam = None

            self.cam_label.clear()

            self.cam_label.setText(
                "No explanation available\n(no detections or no activation)"
            )

            return

        rgb = np.ascontiguousarray(cam)

        h, w, _ = rgb.shape

        self.current_cam = QImage(
            rgb.data,
            w,
            h,
            3 * w,
            QImage.Format.Format_RGB888,
        ).copy()

        self.show_in_label(
            self.cam_label,
            self.current_cam,
        )

    # --------------------------------------------------------
    # STOP
    # --------------------------------------------------------

    def stop_detection(self):

        if self.worker is not None:
            self.worker.stop()

        self.status.setText(
            "Stopping detection..."
        )

        self.stop_button.setEnabled(False)

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    def detection_finished(self, message):

        self.status.setText(
            message.replace("\n", " | ")
        )

        self.open_button.setEnabled(
            self.mode_combo.currentText()
            in ["Photo", "Video"]
        )

        self.start_button.setEnabled(
            self.mode_combo.currentText() == "Webcam"
        )

        self.load_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        QMessageBox.information(
            self,
            "Completed",
            message,
        )

    # --------------------------------------------------------
    # ERROR
    # --------------------------------------------------------

    def detection_error(self, message):

        self.status.setText(
            "Detection failed."
        )

        self.open_button.setEnabled(
            self.mode_combo.currentText()
            in ["Photo", "Video"]
        )

        self.start_button.setEnabled(
            self.mode_combo.currentText() == "Webcam"
        )

        self.load_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        QMessageBox.critical(
            self,
            "Detection Error",
            message,
        )

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    def save_result(self):

        if self.current_image is None:
            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "Choose folder to save results",
            self.save_dir,
        )

        if not folder:
            return

        self.save_dir = folder

        stamp = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )

        detection_path = (
            Path(folder) / f"detection_{stamp}.jpg"
        )

        saved = []

        if self.current_image.save(
            str(detection_path),
            "JPG",
            95,
        ):
            saved.append(detection_path)

        if self.current_cam is not None:

            xai_path = (
                Path(folder) / f"xai_{stamp}.jpg"
            )

            if self.current_cam.save(
                str(xai_path),
                "JPG",
                95,
            ):
                saved.append(xai_path)

        if saved:

            QMessageBox.information(
                self,
                "Saved",
                "Saved:\n" + "\n".join(
                    str(path) for path in saved
                ),
            )

        else:

            QMessageBox.warning(
                self,
                "Error",
                "Could not save the result.",
            )

    # --------------------------------------------------------
    # WINDOW RESIZE
    # --------------------------------------------------------

    def resizeEvent(self, event):

        super().resizeEvent(event)

        if self.current_image is not None:
            self.show_in_label(
                self.preview,
                self.current_image,
            )

        if self.current_cam is not None:
            self.show_in_label(
                self.cam_label,
                self.current_cam,
            )

    # --------------------------------------------------------
    # CLOSE WINDOW
    # --------------------------------------------------------

    def closeEvent(self, event):

        if self.worker is not None and self.worker.isRunning():

            self.worker.stop()
            self.worker.wait()

        self.manager.unload_models()

        event.accept()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = DetectionApp()

    window.show()

    sys.exit(app.exec())
