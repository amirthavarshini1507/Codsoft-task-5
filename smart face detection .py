import cv2
import os
from datetime import datetime

class FaceDetectionProject:

    def __init__(self):
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        self.input_folder = "images"
        self.output_folder = "output"

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

        self.total_images = 0
        self.total_faces = 0

    def banner(self):
        print("=" * 60)
        print("          FACE DETECTION SYSTEM")
        print("=" * 60)
        print("Started :", datetime.now())
        print()

    def process(self):

        if not os.path.exists(self.input_folder):
            print("Images folder not found.")
            return

        files = os.listdir(self.input_folder)

        if len(files) == 0:
            print("No images found.")
            return

        for file in files:

            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            self.total_images += 1

            path = os.path.join(self.input_folder, file)

            image = cv2.imread(path)

            if image is None:
                print("Cannot open:", file)
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            faces = self.face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30,30)
            )

            print("-" * 40)
            print("Image :", file)
            print("Faces :", len(faces))

            self.total_faces += len(faces)

            number = 1

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    image,
                    (x, y),
                    (x+w, y+h),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    image,
                    f"Face {number}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

                number += 1

            output = os.path.join(
                self.output_folder,
                "Detected_" + file
            )

            cv2.imwrite(output, image)

        print("\nProcessing Finished.")

    def report(self):

        print("\n")
        print("=" * 60)
        print("SUMMARY REPORT")
        print("=" * 60)
        print("Total Images :", self.total_images)
        print("Total Faces  :", self.total_faces)
        print("Output Folder:", self.output_folder)
        print("=" * 60)

def main():

    project = FaceDetectionProject()

    project.banner()

    project.process()

    project.report()

if __name__ == "__main__":
    main()