# listen.py
import paho.mqtt.client as mqtt

def on_connect(c, u, f, rc):
    print(f"connected rc={rc}, subscribing...")
    c.subscribe("edge/yolo/fire", qos=1)

def on_message(c, u, msg):
    print(f"{msg.topic}: {msg.payload.decode()}")

c = mqtt.Client()
c.on_connect = on_connect
c.on_message = on_message
c.connect("localhost", 1883)
print("Listening on edge/yolo/bottles — Ctrl+C to stop")
c.loop_forever()