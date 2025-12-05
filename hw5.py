import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import serial
import json
import time
import threading
import numpy as np
import math
from rclpy.executors import MultiThreadedExecutor
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PoseStamped
import heapq


# ============================= TagPoseNode =============================

class TagPoseNode(Node):
    def __init__(self):
        super().__init__('tag_pose_node')
        self.tag_frame = [f"tag_{i}" for i in range(14)]  # tag_0 to tag_13
        self.buf = Buffer()
        self.listener = TransformListener(self.buf, self)
        self.pub = self.create_publisher(Float32MultiArray, 'tag_pose_base', 10)
        self.timer = self.create_timer(0.1, self.tick)
        self.max_tf_age = 3 # seconds: how "recent" a tag must be to count
        self.get_logger().info("TagPoseNode initialized")

    def tick(self):
        """
        Publish ONE message per tick with all *currently* visible tags.

        msg.data = [dist0, bearing0, id0, dist1, bearing1, id1, ...]
        If no tags are visible (or all are stale), publishes an empty array.
        """
        try:
            all_data = []  # [dist0, bearing0, id0, dist1, bearing1, id1, ...]
            now = self.get_clock().now()

            for tag_f in self.tag_frame:
                try:
                    # Latest available transform
                    t = self.buf.lookup_transform('base_link', tag_f, rclpy.time.Time())

                    # Compute age of this transform
                    tf_time = rclpy.time.Time.from_msg(t.header.stamp)
                    age = (now - tf_time).nanoseconds * 1e-9  # seconds

                    if age > self.max_tf_age:
                        # Transform is too old -> consider this tag "not currently seen"
                        # self.get_logger().debug(f"{tag_f} transform too old: {age:.3f}s")
                        continue

                    tag_id = t.child_frame_id
                    x = t.transform.translation.x
                    y = t.transform.translation.y

                    # distance and bearing
                    dist = math.sqrt(x**2 + y**2)
                    dist = abs(63.492*(dist**3) - 108.397*(dist**2) + 62.338*dist - 10.642) / 2
                    bearing = math.atan2(y, x)
                    tag_id_num = float(tag_id.split('_')[-1])  # "tag_3" -> 3.0

                    all_data.extend([dist, bearing, tag_id_num])
                except Exception:
                    # TF for this tag not available at all
                    continue

            # Always publish, even if empty (means "no tags visible right now")
            msg = Float32MultiArray()
            msg.data = all_data
            self.pub.publish(msg)

            if all_data:
                ids = [int(all_data[i+2]) for i in range(0, len(all_data), 3)]
                # self.get_logger().info(f"Detected tags this tick: {ids}")
            # else:
                # self.get_logger().info("No tags detected this tick (all stale or none in view)")

        except Exception as e:
            self.get_logger().debug(f"TF lookup failed: {e}")



# ============================= NavigationNode =============================

import time
import math
import numpy as np
import threading
import heapq
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

class NavigationNode(Node):
    def __init__(self):
        super().__init__('navigation_node')

        # Subscribe to tag data
        self.sub_tag = self.create_subscription(
            Float32MultiArray,
            'tag_pose_base',
            self.tag_callback,
            10
        )

        # Publish motor commands
        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)

        # Live tag state: {tag_id: {"dist": d, "bearing": b, "last_seen": t}}
        self.tag_data = {}
        self.tag_lock = threading.Lock()
        self.last_tag_update = 0.0   # for "have we seen anything at all"
        # How long we treat a tag as "visible" after its last detection
        self.persistence_window = 10.0  # seconds (tune this!)

        self.sequence_completed = False

        # Start navigation sequence in a separate thread
        self.navigation_thread = threading.Thread(target=self.execute_navigation, daemon=True)
        self.navigation_thread.start()

        self.get_logger().info('NavigationNode initialized')

    # ------------------ Tag handling / motion ------------------

    def tag_callback(self, msg):
        """
        msg.data = [dist0, bearing0, id0, dist1, bearing1, id1, ...] OR []
        We UPDATE entries for tags we see in this message, and leave others in
        self.tag_data so that they can persist briefly.
        """
        data = msg.data
        now = time.time()

        with self.tag_lock:
            # Update / insert tags seen in this message
            for i in range(0, len(data), 3):
                dist = data[i]
                bearing = data[i + 1]
                tag_id = int(data[i + 2])
                self.tag_data[tag_id] = {
                    "dist": dist,
                    "bearing": bearing,
                    "last_seen": now,
                }

            self.last_tag_update = now

            # Optional: prune very old entries so dict doesn't grow forever
            to_delete = []
            for tag_id, info in self.tag_data.items():
                if now - info["last_seen"] > 5.0:  # hard cap, >> persistence_window
                    to_delete.append(tag_id)
            for tag_id in to_delete:
                del self.tag_data[tag_id]

            # For debugging: which tags are "live" with persistence?
            # live_ids = [
            #     tid for tid, info in self.tag_data.items()
            #     if now - info["last_seen"] <= self.persistence_window
            # ]
        # self.get_logger().info(f"Visible tags (with persistence): {live_ids}")

    def _get_live_tag(self, tag, max_age=None):
        """
        Return (dist, bearing) for tag if seen within max_age seconds, else None.
        If max_age is None, use self.persistence_window.
        """
        if max_age is None:
            max_age = self.persistence_window

        now = time.time()
        with self.tag_lock:
            info = self.tag_data.get(tag)
            if not info:
                return None
            if now - info["last_seen"] > max_age:
                return None
            return info["dist"], info["bearing"]

    def DistTag(self, tag, max_age=None):
        """Return distance to given tag if seen recently; else None."""
        res = self._get_live_tag(tag, max_age=max_age)
        if res is None:
            return None
        dist, _ = res
        return dist

    def is_tag_visible(self, tag, max_age=None):
        return self._get_live_tag(tag, max_age=max_age) is not None

    def send_motor_command(self, L, R):
        """Send motor command to motor_commands topic"""
        msg = Float32MultiArray()
        msg.data = [L, R]
        self.motor_pub.publish(msg)
        # self.get_logger().info(f"Sent motor command: L={L:.2f}, R={R:.2f}")

    def move_to(self, cmd):
        start = time.time()
        while time.time() - start < cmd["duration"]:
            if self.sequence_completed:
                break
            self.send_motor_command(cmd["L"], cmd["R"])
            time.sleep(0.1)  # Send commands at 10Hz

    def findTag(self, tag):
        """Spin until the tag is in the current view (live, with persistence), then orient."""
        self.get_logger().info(f"Searching for tag {tag}...")
        while not self.is_tag_visible(tag):
            # Debug: which tags are currently "live" with hysteresis?
            now = time.time()
            with self.tag_lock:
                live_ids = [
                    tid for tid, info in self.tag_data.items()
                    if now - info["last_seen"] <= self.persistence_window
                ]
            self.get_logger().info(f"Visible tags (with persistence) while searching: {live_ids}")

            # search by slowly spinning
            self.move_to({"L": -0.25, "R": 0.25, "duration": 0.2})
            self.move_to({"L": 0.0, "R": 0.0, "duration": 1.0})
            time.sleep(0.1)

        self.orientTowardsTag(tag)

    def orientTowardsTagCorner(self, tag):
        """Rotate while the tag is actually visible and bearing is large (with persistence)."""
        self.get_logger().info(f"Orienting towards tag {tag}")
        start = time.time()

        while True:
            res = self._get_live_tag(tag)
            if res is None:
                self.get_logger().warn(f"Lost sight of tag {tag} (stale beyond {self.persistence_window}s)")
                break

            dist, bearing = res
            self.get_logger().info(
                f"Orienting to tag {tag}, bearing={bearing:.3f}, dist={dist:.3f}"
            )

            if bearing <= -0.6 and bearing >= -0.9: # want to the right of aprilTag
                break

            if bearing >= -0.6:
                self.send_motor_command(-0.3, 0.3)
            else:
                self.send_motor_command(0.3, -0.3)

            self.move_to({"L": 0.0, "R": 0.0, "duration": 0.1})

            if time.time() - start > 5.0:  # safety timeout
                self.get_logger().warn("Timeout while orienting to tag")
                break

    def orientTowardsTag(self, tag):
        """Rotate while the tag is actually visible and bearing is large (with persistence)."""
        self.get_logger().info(f"Orienting towards tag {tag}")
        start = time.time()

        while True:
            res = self._get_live_tag(tag)
            if res is None:
                self.get_logger().warn(f"Lost sight of tag {tag} (stale beyond {self.persistence_window}s)")
                break

            dist, bearing = res
            self.get_logger().info(
                f"Orienting to tag {tag}, bearing={bearing:.3f}, dist={dist:.3f}"
            )

            if abs(bearing) <= 0.1: # want to the right of aprilTag
                break

            if bearing > 0:
                self.send_motor_command(-0.3, 0.3)
            else:
                self.send_motor_command(0.3, -0.3)

            self.move_to({"L": 0.0, "R": 0.0, "duration": 0.1})

            if time.time() - start > 5.0:  # safety timeout
                self.get_logger().warn("Timeout while orienting to tag")
                break

    # ------------------ Geometry / path planning helpers ------------------

    def build_obstacle(self, tag_left, tag_right, tag_top, tag_bottom):
        """
        Uses tag positions on top, left, right, and bottom of obstacles to estimate obstacle dims.
        Returns 4 rectangle corners in order: BL, BR, TR, TL.
        """
        width = abs(tag_right[0] - tag_left[0])
        height = abs(tag_top[1] - tag_bottom[1])

        # Obstacle center
        cx = (tag_left[0] + tag_right[0]) / 2.0
        cy = (tag_top[1] + tag_bottom[1]) / 2.0

        # Rectangle corners
        corners = [
            [cx - width / 2, cy - height / 2],  # Bottom-left
            [cx + width / 2, cy - height / 2],  # Bottom-right
            [cx + width / 2, cy + height / 2],  # Top-right
            [cx - width / 2, cy + height / 2],  # Top-left
        ]
        return corners

    def dist(self, points, i, j):
        return np.linalg.norm(np.array(points[i]) - np.array(points[j]))

    def ccw(self, A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

    def proper_intersect(self, A, B, C, D):
        return self.ccw(A, C, D) != self.ccw(B, C, D) and self.ccw(A, B, C) != self.ccw(A, B, D)

    def segment_blocked(self, p1, p2, rect):
        """
        Check intersection of segment p1->p2 with rectangle edges ONLY.
        rect: list of 4 corners [BL, BR, TR, TL].
        """
        edges = [
            (rect[0], rect[1]),
            (rect[1], rect[2]),
            (rect[2], rect[3]),
            (rect[3], rect[0])
        ]
        for e1, e2 in edges:
            if self.proper_intersect(p1, p2, e1, e2):
                return True
        return False

    def build_visibility_graph(self, points):
        """
        points: [obstacle corners (0-3), start(4), goal(5), env corners (6+)]
        returns adjacency matrix with distances or 0 if no edge.
        """
        adj_matrix = np.zeros((len(points), len(points)))
        obst = points[:4]  # first 4 points are obstacle corners

        for i in range(len(points)):
            for j in range(len(points)):
                if i == j:
                    continue

                # No direct edge from start to goal
                if (i == 4 and j == 5) or (i == 5 and j == 4):
                    continue

                # rule: obstacle diagonals are NOT visible
                if (i, j) in [(0, 2), (2, 0), (1, 3), (3, 1)]:
                    continue

                p1 = np.array(points[i])
                p2 = np.array(points[j])

                if self.segment_blocked(p1, p2, obst):
                    continue

                adj_matrix[i][j] = self.dist(points, i, j)

        return adj_matrix

    def reconstruct_path(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return list(reversed(path))


    def map_node_to_tag(self, node):
        """
        Map a node (x, y) to the nearest tag ID based on predefined positions.
        Returns the tag ID if within a threshold distance, else None.
        """
        tag_positions = {
            4: [-1.8, 1.5],
            8: [-1.3, 1.5],
            7: [-1.5, 1.69],
            1:  [-1.0, 1.35],
            9: [-3, 3],
            3: [-3, 0]
        }

        minDist = float('inf')
        closestTag = None
        for tag_id, pos in tag_positions.items():
            dist = self.compute_distance(node, pos)
            if dist < minDist:
                closestTag = tag_id
                minDist = dist

        return closestTag


    # ------------------ High-level navigation sequence ------------------

    def execute_navigation(self):
        """Main navigation sequence"""
        self.get_logger().info("Waiting for tag data...")
        start_wait_time = time.time()

        # Wait up to 10 seconds for any tag data (including "no tags" messages)
        while not self.sequence_completed and (time.time() - start_wait_time < 10.0):
            with self.tag_lock:
                has_any_update = (self.last_tag_update > 0.0)
            if has_any_update:
                self.get_logger().info("Tag data received (possibly empty), starting sequence")
                break
            time.sleep(0.05)
        else:
            self.get_logger().warn("No tag data received within timeout, starting sequence anyway")

        v = 0.37  # m/s

        # ---- Your planning demo logic (unchanged structurally) ----

        LIMIT = 30
        i = 0
        while i < LIMIT:
            # Move within bounds. As long we reach limit of aprilTags on other side. keep moving forward
            self.get_logger().info(f"Iteration {i+1} of {LIMIT}: Moving forward until no more tags ahead...")
            AllTags = [1,2,3,4,5,6,7,8,9,0,10,11,12,13]
            AnyTagVisible = [tag for tag in AllTags if self.is_tag_visible(tag)]
            while AnyTagVisible == []:
                time.sleep(5)
                AnyTagVisible = [tag for tag in AllTags if self.is_tag_visible(tag)]
            # np.randomAnyTagVisible
            # print(AnyTagVisible)
            tag = np.random.choice(AnyTagVisible)
            print(tag)
            self.orientTowardsTag(tag)

            
            DistFromTag = self.DistTag(tag)
            while True:
                # If tag disappeared, break
                if DistFromTag is None:
                    self.get_logger().warn(f"Lost tag {tag} while approaching")
                    break

                # If we're close enough, stop approaching
                if DistFromTag <= 0.4:
                    self.send_motor_command(0.0, 0.0)
                    break

                # 1. Re-orient towards tag
                self.orientTowardsTag(tag)

                # 2. Move forward a bit
                self.send_motor_command(0.25, 0.25)
                time.sleep(0.3)

                DistFromTag = self.DistTag(tag)

            # rotate in place to look for next tag (this is random)
            # random time to rotate 90 - 270 degrees
            start_wait_time = time.time()
            rotate_time = np.random.uniform(1.0, 2.0)
            while (time.time() - start_wait_time < rotate_time):
                self.send_motor_command(0.25, -0.25)
                time.sleep(0.1)
            self.send_motor_command(0.0, 0.0)
            time.sleep(1.0)
            i += 1
            # randomly rotate to go back to environment 
           
            

        self.get_logger().info("Navigation sequence completed")

# ============================= MotorControllerNode =============================

class MotorControllerNode(Node):
    def __init__(self):
        super().__init__('motor_controller_node')

        # Subscribe to motor commands
        self.subscription = self.create_subscription(
            Float32MultiArray,
            'motor_commands',
            self.motor_command_callback,
            10
        )

        # Initialize serial connection
        self.robot = None
        self.serial_initialized = False
        self.init_serial()

        # Motor command state
        self.motor_command = {"T": 1, "L": 0.0, "R": 0.0}
        self.running = True

        # Safety timeout variables
        self.last_command_time = time.time()
        self.timeout_duration = 0.15
        self.command_lock = threading.Lock()
        self.timeout_active = False

        # Start serial communication thread
        if self.serial_initialized:
            self.tx_thread = threading.Thread(target=self.send_serial_commands, daemon=True)
            self.tx_thread.start()
            self.get_logger().info('MotorControllerNode started successfully')
        else:
            self.get_logger().error('Serial port not available - motor control disabled')

    def init_serial(self):
        """Initialize serial connection"""
        try:
            self.robot = serial.Serial('/dev/ttyUSB0', 115200, timeout=0.1)
            self.serial_initialized = True
            self.get_logger().info('Serial connection established on /dev/ttyUSB0')
        except Exception as e:
            self.get_logger().error(f'Failed to establish serial connection: {str(e)}')
            self.robot = None
            self.serial_initialized = False

    def motor_command_callback(self, msg):
        """Receive motor commands from topic"""
        try:
            if len(msg.data) < 2:
                return

            L = float(msg.data[0])
            R = float(msg.data[1])

            # Clip values to valid range
            L = np.clip(L, -0.5, 0.5)
            R = np.clip(R, -0.5, 0.5)

            # Update command with thread safety
            with self.command_lock:
                self.motor_command = {"T": 1, "L": L, "R": R}
                self.last_command_time = time.time()

                if self.timeout_active:
                    self.timeout_active = False

        except Exception as e:
            self.get_logger().error(f'Error processing motor command: {str(e)}')

    def check_timeout(self):
        """Check if commands have timed out and apply safety stop if needed"""
        current_time = time.time()

        with self.command_lock:
            time_since_last_command = current_time - self.last_command_time

            if time_since_last_command > self.timeout_duration:
                if not self.timeout_active:
                    self.get_logger().warn(
                        f'No motor commands received for {time_since_last_command:.1f}s - applying safety stop'
                    )
                    self.timeout_active = True

                self.motor_command = {"T": 1, "L": 0.0, "R": 0.0}
                return True

        return False

    def send_serial_commands(self):
        """Send motor commands to robot via serial"""
        while self.running and rclpy.ok():
            # Check for timeout
            self.check_timeout()

            # Send command if serial is available
            if self.serial_initialized and self.robot and self.robot.is_open:
                try:
                    with self.command_lock:
                        command_str = json.dumps(self.motor_command) + '\n'
                        self.robot.write(command_str.encode('utf-8'))
                except Exception as e:
                    self.get_logger().error(f'Serial write error: {e}')
                    self.serial_initialized = False

            time.sleep(0.05)  # 20Hz

    def destroy_node(self):
        """Cleanup operations when node is destroyed"""
        self.running = False

        # Send stop command before closing
        try:
            if self.robot and self.robot.is_open and rclpy.ok():
                stop_command = json.dumps({"T": 1, "L": 0.0, "R": 0.0}) + '\n'
                self.robot.write(stop_command.encode('utf-8'))
                self.get_logger().info('Robot stopped')
        except Exception:
            pass

        # Close serial connection
        try:
            if self.robot:
                self.robot.close()
                self.get_logger().info('Serial connection closed')
        except Exception:
            pass
        super().destroy_node()


# ============================= main =============================

def main(args=None):
    rclpy.init(args=args)

    tag_pose_node = TagPoseNode()
    navigation_node = NavigationNode()
    motor_controller_node = MotorControllerNode()

    executor = MultiThreadedExecutor()
    executor.add_node(tag_pose_node)
    executor.add_node(navigation_node)
    executor.add_node(motor_controller_node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error during execution: {e}")
    finally:
        try:
            tag_pose_node.destroy_node()
            navigation_node.destroy_node()
            motor_controller_node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
        return 0


if __name__ == '__main__':
    main()
