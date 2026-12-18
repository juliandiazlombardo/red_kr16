"""
Moves the robot of the lab simulation to a list of poses, using a network.

In RViz, "target" is the pose we ask for and "tool0" is where the robot ended up.
If the network is right, both frames overlap.
"""
import sys
from select import select

import rclpy
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster


def simulate(predict_q, poses):
    """predict_q is the network: a function pose (N, 4, 4) -> q (N, 6)"""
    # The q of all the poses at once, before moving the robot. The diffusion model
    # needs about 1 s, and a pause that long would give the robot to the sliders.
    print(f"Computing q for {len(poses)} poses...")
    qs = predict_q(poses)

    rclpy.init()
    node = rclpy.create_node("neural_network")
    robot = node.create_publisher(JointState, "/main_control/command", 10)
    rviz = TransformBroadcaster(node)

    # When paused we send zero velocity, so the robot stays where it is
    stay = JointState()
    stay.velocity = [0.0] * 6
    paused = False
    print("Enter: pause / resume     Ctrl+C: quit")

    for i, (M, q) in enumerate(zip(poses, qs)):
        print(f"pose {i + 1}")

        # The q for the robot
        command = JointState()
        command.position = q.tolist()

        # The target pose drawn in RViz
        target = TransformStamped()
        target.header.frame_id = "base_link"
        target.child_frame_id = "target"
        t = target.transform.translation
        t.x, t.y, t.z = M[:3, 3].tolist()
        r = target.transform.rotation
        r.x, r.y, r.z, r.w = Rotation.from_matrix(M[:3, :3].tolist()).as_quat().tolist()

        # Send it 10 times per second during 5 s: if we stop sending,
        # the sliders of the lab window take back the control of the robot.
        sent = 0
        while sent < 50:
            if not rclpy.ok():
                return
            robot.publish(stay if paused else command)
            target.header.stamp = node.get_clock().now().to_msg()
            rviz.sendTransform(target)

            # Wait 0.1 s; if Enter is pressed meanwhile, pause or resume
            if select([sys.stdin], [], [], 0.1)[0]:
                sys.stdin.readline()
                paused = not paused
                print("-- PAUSED (Enter to resume)" if paused else "-- Resumed")
            if not paused:
                sent += 1
