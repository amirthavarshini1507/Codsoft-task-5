import cv2
import os

class FaceDetectionSystem:

    def __init__(self):
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.input_folder = "images"
        self.output_folder = "output"

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def process_images(self):

        if not os.path.exists(self.input_folder):
            print("Images folder not found.")
            return

        image_list = os.listdir(self.input_folder)

        total_images = 0
        total_faces = 0

        print("=" * 50)
        print("      FACE DETECTION SYSTEM")
        print("=" * 50)

        for file in image_list:

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                total_images += 1

                image_path = os.path.join(self.input_folder, file)

                image = cv2.imread(image_path)

                if image is None:
                    print(f"Cannot open {file}")
                    continue

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                faces = self.detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30)
                )

                count = len(faces)
                total_faces += count

                print(f"{file} : {count} face(s) detected")

                for (x, y, w, h) in faces:

                    cv2.rectangle(
                        image,
                        (x, y),
                        (x + w, y + h),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        image,
                        "Face",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                output_path = os.path.join(self.output_folder, file)

                cv2.imwrite(output_path, image)

        print("\nProcessing Completed")
        print("--------------------------")
        print("Total Images :", total_images)
        print("Total Faces  :", total_faces)
        print("Results saved in output folder")
        print("=" * 50)


def main():

    system = FaceDetectionSystem()

    system.process_images()


if __name__ == "__main__":
    main()