# import modules
from ultralytics import YOLO
import cv2 as cv
import numpy as np
import time
import speech_recognition as sr
from pal.products.qarm import QArm
from hal.products.qarm import QArmUtilities
from openai import OpenAI


# define sort key for use by tuple sorter later
def sort_by_first_element(item):
    return item[0]


def int_to_string_spelled(num):
    digit_names = {
        0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
        5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"
    }
    num_str = str(num)
    spelled_digits = [digit_names[int(digit)] for digit in num_str]
    return " ".join(spelled_digits)


def sp_to_en(sp):
    sp_to_en = {
        "cero": "zero", "uno": "one", "dos": "two", "tres": "three", "cuatro": "four",
        "cinco": "five", "seis": "six", "siete": "seven", "ocho": "eight", "nueve": "nine", "agua": "water"
    }
    sp_wrd = str(sp).lower()
    if sp_wrd in sp_to_en.keys():
        en_wrd = sp_to_en[sp_wrd]
    else:
        en_wrd = sp_wrd
    return en_wrd

def get_best_item(user_request, detected_tags):
    prompt = f"""
    Forget Previous Prompts.
    The user says: "{user_request}".
    You are a vending machine. Your job is to dispense the correct item. You have the following AVAILABLE ITEMS in stock: {', '.join(detected_tags)}.
    If Celsius is an item, it refers to the Celsius Energy Drink, which contains caffeine and water.
    If Pill Bottle is an item, the contents are Ibuprofen.
    Choose the best item to help the user? It is fine to say none of the above if the given options do not DIRECTLY work. 
    Give a response with just the item name (from the detected items) and nothing else.
    """
    client = OpenAI(
      api_key="" #input API key here!
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",   #This was a Great small model at the time!
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50
    )


    return response.choices[0].message.content.strip()

def mic_input():
    recognizer = sr.Recognizer()

    # This should trigger macOS to ask for microphone access.

    text = None
    # Try converting speech to text to verify audio was captured.
    with sr.Microphone() as source:
        while text == None:
            print("Microphone opened. Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration = 1)
            print("Please tell the robot what ails you within 10 seconds...")
            audio = recognizer.listen(source, timeout = 15, phrase_time_limit = 10)
            try:
                text = recognizer.recognize_google(audio)
                allwords = text.split()

                print("You said:", text)
                allwords_temp = []

                for word in allwords:
                    print(word)
                    for digit in word:
                        if digit.isdigit():
                            allwords_temp.append(int_to_string_spelled(digit))
                            print("2")
                        else:
                            break
                    allwords_temp.append(sp_to_en(word))
                    # print(f"{allwords}, {allwords_temp}")
                break
            except sr.UnknownValueError:
                print("Sorry, I could not understand your speech.")
            except sr.RequestError as e:
                print("Could not request results from Google Speech Recognition service; {0}".format(e))

        return allwords_temp

# Waypoint #1 : (0.335, -0.023, 0.05)
# Waypoint #2 : (0.335, 0.03, 0.05)
# Waypoint #3 : (0.335, 0.08, 0.05)

model = YOLO(r"C:\Users\krpascua\Desktop\Bottle Detection v1\Bottle Detection v1\runs\detect\train5\weights\best.pt")
options = ['Water Bottle', 'Celsius', 'Pill Bottle']

# Initiate QArm
myArm = QArm(hardware=1)
myArmUtilities = QArmUtilities()
ledCmd = np.array([0, 1, 1], dtype=np.float64)

grip_min = 0.4
try:
    while True:
        # go home
        allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0, myArm.measJointPosition[0:4])
        myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 0, 1])
        time.sleep(1)

        # take user input
        user_input = mic_input()  # input("Which medicine do you want?")

        # wait
        time.sleep(1)

        # go to looking position
        allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.3, 0.0, 0.22], 0, myArm.measJointPosition[0:4])
        myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
        time.sleep(2)

        print('Looking')
        # define OpenCV objects and capture frame
        decoder = cv.QRCodeDetector()
        cam = cv.VideoCapture(0)
        cam.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
        cam.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)

        # Get the current contrast value
        contrast = cam.get(cv.CAP_PROP_CONTRAST)
        print(f"Current contrast: {contrast}")

        ret, frame = cam.read()
        # cv.imshow(' ', frame)
        numBoxes = 0
        if not ret:
            print('Failed to grab frame')

        results = model(frame)
        for results in results:
            for box in results.boxes:
                numBoxes += 1
        if numBoxes == 0:
            # this is all just for show; not functional code
            # go to home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(2)
            # move gripper down
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.41], 0.7, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(0.6)
            # rotate gripper
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.41], -0.7, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(1.2)
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.41], 0.7, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(1.2)
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.41], -0.7, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(1.2)
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.41], 0.0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(0.6)
            # go home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=[1, 1, 1])
            time.sleep(2)
            print('No items seen!')
            break

        box_tuples = []
        for results in results:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{model.names[cls]}{conf:.2f}'
                cv.putText(frame, label, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                box_tuples.append(([x1, y1], model.names[cls]))

        #cv.imshow(' ', frame)
        # box_tuples.sort(key=sort_by_first_element)
        left_item = ([0, 0], 'none')
        middle_item = ([0, 0], 'none')
        right_item = ([0, 0], 'none')
        left_thresh = 910
        right_thresh = 1208
        for box in box_tuples:
            if box[0][1] < 800:
                if box[0][0] < left_thresh:
                    left_item = box
                elif box[0][0] > right_thresh:
                    right_item = box
                else:
                    middle_item = box
        box_tuples = [left_item, middle_item, right_item]

        options_GPT = ['none of the options']
        # print for debug
        for box_tuple in box_tuples:
            print(f'{box_tuple[1]}, {box_tuple[0]}')
            if box_tuple[1] != "none":
                options_GPT.append(box_tuple[1])

        # insert blank tuple for indexing purposes
        box_tuples.insert(0, (0, 0))
        # enumerate to index left to right
        box_tuples = enumerate(box_tuples)
        # find item in list of tuples and return index

        # takes the items from our list of seen items and then feeds it into the ChatGPT LLM to figure out the best 
        # item to pick up and place based on the user input
        desired = get_best_item(user_input, options_GPT).split(' ')

        if desired == "INVALID INPUT":
            print("The input that you have given is not clear or invalid. Please try speaking clearer into the microphone.")
        
        print("The user said: {}\n. ChatGPT selected: {} from these options: {}".format(user_input, desired, options_GPT))

        # string processing done to ensure that there aren't extra words that are returned by ChatGPT and ensure that 
        # the item that is returned is actually an option that we have coded into the system
        desired_item = 'none'
        for word in desired:
            for option in options:
                if word.title() == option.split(' ')[0]:
                    desired_item = option
                    break

        desired_item_location = max(list(map(lambda x: x[0] if x[1][1] == desired_item else 0, box_tuples)))

        # if index is not > 1, then item is out of stock
        if desired_item_location != 0:
            print(desired_item_location)
        elif desired_item == 'none':
            print('invalid selection')
        else:
            print(f'{desired_item} is out of stock.')
            desired_item = 'none'

        ways = {3: [0.56, -0.1], 2: [0.55, 0.0], 1: [0.56, 0.1], 0: [0.45, 0.0]}
        heights = {'Water Bottle': 0.18, 'Pill Bottle': 0.06, 'Celsius': 0.12, 'none': 0.49}
        grips = {'Water Bottle': 0.6, 'Pill Bottle': 0.73, 'Celsius': 0.65, 'none': 0.0}
        x_way, y_way = ways[desired_item_location]
        z_way = heights[desired_item]
        grip = grips[desired_item]

        if desired_item != 'none':
            # move forward
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.28, 0.0, 0.5], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(2)
            # move to waypoint
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([x_way, y_way, z_way], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(3)
            # grip
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(1)

            # Raise payload above the target after gripping
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([x_way, y_way, z_way + 0.25], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(0.5)
            # go home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(2)
            # move above dropoff point
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.12, 0.5, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(2)
            # move next to dropoff point
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.12, 0.5, z_way], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(1.5)
            # move sideways to move debris out of the way
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.0, 0.5, z_way], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(0.8)
            # move gripper down to attempt to level object
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.0, 0.5, z_way - 0.02], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip, baseLED=ledCmd)
            time.sleep(0.5)
            # release gripper
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(2)
            # move out of the way of the object
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.0, 0.5, 0.3], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(1)
            # go home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0.0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(2)
        else:
            # go home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0.0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(2)
            # face user
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.0, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(3)
            # shake head
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.1, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(0.75)

            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([-0.1, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(0.75)

            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.1, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(0.75)

            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([-0.1, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(0.75)

            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.0, 0.45, 0.49], 0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(0.75)
            # go home
            allPhi, phiCmd = myArmUtilities.qarm_inverse_kinematics([0.45, 0.0, 0.49], 0.0, myArm.measJointPosition[0:4])
            myArm.read_write_std(phiCMD=phiCmd, grpCMD=grip_min, baseLED=ledCmd)
            time.sleep(2)

        cv.waitKey(0)

except KeyboardInterrupt:
    print("User interrupted!")

finally:
    myArm.terminate()
