import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class TrackDebugViewer(Node):
    def __init__(self):
        super().__init__('track_debug_viewer')
        self.bridge = CvBridge()
        self.debug_frame = None
        self.frame_count = 0
        self.window_name = 'track_debug_viewer'
        self.show_window = bool(os.environ.get('DISPLAY'))
        self.target_width = 1800
        self.target_height = 900

        self.declare_parameter('debug_topic', '/debug_image')
        self.debug_topic = self.get_parameter('debug_topic').value

        self.create_subscription(
            Image,
            self.debug_topic,
            self.debug_callback,
            rclpy.qos.qos_profile_sensor_data,
        )

        self.timer = self.create_timer(0.1, self.render)

        if self.show_window:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, self.target_width, self.target_height)
                self.get_logger().info(
                    f'visualizing debug={self.debug_topic}'
                )
            except cv2.error:
                self.show_window = False
                self.get_logger().warning('failed to open OpenCV window, using headless mode')
        if not self.show_window:
            self.get_logger().warning(
                f'DISPLAY is not set, subscribing to debug={self.debug_topic}'
            )

    def debug_callback(self, msg: Image) -> None:
        if msg.encoding == 'mono8':
            mono = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            self.debug_frame = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
        else:
            self.debug_frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def render(self) -> None:
        if self.debug_frame is None:
            return

        canvas = self.prepare_panel(self.debug_frame)
        self.frame_count += 1

        if self.show_window:
            cv2.imshow(self.window_name, canvas)
            cv2.waitKey(1)
        elif self.frame_count == 1 or self.frame_count % 20 == 0:
            self.get_logger().info('received debug frame')

    def prepare_panel(self, frame):
        if frame is None:
            panel = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
            return panel

        panel = frame.copy()
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        height, width = panel.shape[:2]
        scale = min(
            self.target_width / float(max(width, 1)),
            self.target_height / float(max(height, 1)),
        )
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        panel = cv2.resize(panel, (resized_width, resized_height))
        return panel

    def destroy_node(self):
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TrackDebugViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
