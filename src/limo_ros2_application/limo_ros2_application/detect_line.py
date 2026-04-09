import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class DetectLine(Node):
    def __init__(self):
        self.br = CvBridge()

        super().__init__('detect_line')
        self.subscription = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            rclpy.qos.qos_profile_sensor_data,
        )
        self.subscription

        self.dis_publisher = self.create_publisher(Float32, 'distance_y', 10)
        self.debug_publisher = self.create_publisher(Image, 'debug_image', 10)
        self.timer_ = self.create_timer(0.1, self.timer_callback)

        self.declare_parameter('roi_x_l', 0)
        self.declare_parameter('roi_x_h', 320)
        self.declare_parameter('roi_y_l', 220)
        self.declare_parameter('roi_y_h', 480)

        self.roi_x_l = self.get_parameter('roi_x_l')
        self.roi_x_h = self.get_parameter('roi_x_h')
        self.roi_y_l = self.get_parameter('roi_y_l')
        self.roi_y_h = self.get_parameter('roi_y_h')

        self.declare_parameter('lane_h_l', 0)
        self.declare_parameter('lane_l_l', 90)
        self.declare_parameter('lane_s_l', 100)
        self.declare_parameter('lane_h_h', 60)
        self.declare_parameter('lane_l_h', 220)
        self.declare_parameter('lane_s_h', 255)
        self.declare_parameter('white_h_l', 0)
        self.declare_parameter('white_l_l', 170)
        self.declare_parameter('white_s_l', 0)
        self.declare_parameter('white_h_h', 180)
        self.declare_parameter('white_l_h', 255)
        self.declare_parameter('white_s_h', 120)

        lane_h_l = self.get_parameter('lane_h_l')
        lane_l_l = self.get_parameter('lane_l_l')
        lane_s_l = self.get_parameter('lane_s_l')
        lane_h_h = self.get_parameter('lane_h_h')
        lane_l_h = self.get_parameter('lane_l_h')
        lane_s_h = self.get_parameter('lane_s_h')
        white_h_l = self.get_parameter('white_h_l')
        white_l_l = self.get_parameter('white_l_l')
        white_s_l = self.get_parameter('white_s_l')
        white_h_h = self.get_parameter('white_h_h')
        white_l_h = self.get_parameter('white_l_h')
        white_s_h = self.get_parameter('white_s_h')

        self.yellow_lane_low = np.array(
            [lane_h_l.value, lane_l_l.value, lane_s_l.value],
            dtype=np.uint8,
        )
        self.yellow_lane_high = np.array(
            [lane_h_h.value, lane_l_h.value, lane_s_h.value],
            dtype=np.uint8,
        )
        self.white_lane_low = np.array(
            [white_h_l.value, white_l_l.value, white_s_l.value],
            dtype=np.uint8,
        )
        self.white_lane_high = np.array(
            [white_h_h.value, white_l_h.value, white_s_h.value],
            dtype=np.uint8,
        )

        self.declare_parameter('reference_distance', 320)
        self.reference_distance = self.get_parameter('reference_distance')

        self.declare_parameter('nwindows', 10)
        self.declare_parameter('window_margin', 35)
        self.declare_parameter('minpix', 20)
        self.declare_parameter('histogram_threshold', 1000)
        self.declare_parameter('initial_left_x', 160)
        self.declare_parameter('initial_right_x', 480)

        self.nwindows = max(1, int(self.get_parameter('nwindows').value))
        self.window_margin = max(5, int(self.get_parameter('window_margin').value))
        self.minpix = max(1, int(self.get_parameter('minpix').value))
        self.histogram_threshold = max(1, int(self.get_parameter('histogram_threshold').value))
        self.initial_left_x = int(self.get_parameter('initial_left_x').value)
        self.initial_right_x = int(self.get_parameter('initial_right_x').value)

        self.declare_parameter('bev_src_top_y', 300)
        self.declare_parameter('bev_src_bottom_y', 470)
        self.declare_parameter('bev_src_top_left_x', 220)
        self.declare_parameter('bev_src_top_right_x', 420)
        self.declare_parameter('bev_src_bottom_left_x', 30)
        self.declare_parameter('bev_src_bottom_right_x', 610)
        self.declare_parameter('bev_base_width', 640)
        self.declare_parameter('bev_base_height', 480)

        self.bev_src_top_y = int(self.get_parameter('bev_src_top_y').value)
        self.bev_src_bottom_y = int(self.get_parameter('bev_src_bottom_y').value)
        self.bev_src_top_left_x = int(self.get_parameter('bev_src_top_left_x').value)
        self.bev_src_top_right_x = int(self.get_parameter('bev_src_top_right_x').value)
        self.bev_src_bottom_left_x = int(self.get_parameter('bev_src_bottom_left_x').value)
        self.bev_src_bottom_right_x = int(self.get_parameter('bev_src_bottom_right_x').value)
        self.bev_base_width = max(1, int(self.get_parameter('bev_base_width').value))
        self.bev_base_height = max(1, int(self.get_parameter('bev_base_height').value))

        self.declare_parameter('debug_image_num', 2)
        self.debug_sequence = self.get_parameter('debug_image_num')

        self.sub_flag = False
        self.image_ = np.zeros((1, 1, 3), dtype=np.uint8)
        self.roi_ = np.zeros((1, 1, 3), dtype=np.uint8)
        self.mask_yellow = np.zeros((1, 1), dtype=np.uint8)
        self.bev_image = np.zeros((1, 1, 3), dtype=np.uint8)
        self.debug_frame = np.zeros((1, 1, 3), dtype=np.uint8)
        self.last_left_x = self.initial_left_x
        self.last_right_x = self.initial_right_x

    def _annotate_panel(self, image, label):
        panel = image.copy()
        cv2.rectangle(panel, (0, 0), (220, 34), (0, 0, 0), -1)
        cv2.putText(
            panel,
            label,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return panel

    def _resize_to_height(self, image, target_height):
        if image.shape[0] == target_height:
            return image
        scale = target_height / float(max(image.shape[0], 1))
        target_width = max(1, int(round(image.shape[1] * scale)))
        return cv2.resize(image, (target_width, target_height))

    def _scaled_bev_source_points(self, image_width, image_height):
        scale_x = image_width / float(self.bev_base_width)
        scale_y = image_height / float(self.bev_base_height)
        src = np.float32(
            [
                [self.bev_src_top_left_x * scale_x, self.bev_src_top_y * scale_y],
                [self.bev_src_top_right_x * scale_x, self.bev_src_top_y * scale_y],
                [self.bev_src_bottom_right_x * scale_x, self.bev_src_bottom_y * scale_y],
                [self.bev_src_bottom_left_x * scale_x, self.bev_src_bottom_y * scale_y],
            ]
        )
        src[:, 0] = np.clip(src[:, 0], 0, max(image_width - 1, 0))
        src[:, 1] = np.clip(src[:, 1], 0, max(image_height - 1, 0))
        return src

    def apply_birds_eye_view(self, image):
        height, width = image.shape[:2]
        src = self._scaled_bev_source_points(width, height)
        dst = np.float32(
            [
                [0, 0],
                [width, 0],
                [width, height],
                [0, height],
            ]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, matrix, (width, height))
        return warped

    def _build_camera_bev_panel(self, image, src_points):
        camera_panel = image.copy()
        polygon = src_points.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(camera_panel, [polygon], True, (0, 255, 255), 3)

        top_left = tuple(polygon[0][0])
        bottom_right = tuple(polygon[2][0])
        cv2.putText(
            camera_panel,
            'BEV source',
            (top_left[0], max(30, top_left[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(camera_panel, top_left, 6, (255, 0, 0), -1)
        cv2.circle(camera_panel, bottom_right, 6, (0, 0, 255), -1)
        return self._annotate_panel(camera_panel, 'Camera + BEV source')

    def _build_bev_preview_panel(self, bev_image):
        return self._annotate_panel(bev_image, 'Warped BEV')

    def _compose_debug_frame(self, camera_panel, bev_panel, mask_panel):
        target_height = max(camera_panel.shape[0], bev_panel.shape[0], mask_panel.shape[0])
        panels = [
            self._resize_to_height(camera_panel, target_height),
            self._resize_to_height(bev_panel, target_height),
            self._resize_to_height(mask_panel, target_height),
        ]
        return cv2.hconcat(panels)

    def _find_two_histogram_peaks(self, binary_mask):
        histogram = np.sum(binary_mask[binary_mask.shape[0] // 2 :, :], axis=0)
        width = histogram.shape[0]
        mid = width // 2

        left_seed = self.initial_left_x if self.last_left_x is None else self.last_left_x
        right_seed = self.initial_right_x if self.last_right_x is None else self.last_right_x

        if mid > 0:
            left_hist = histogram[:mid]
            if left_hist.size > 0:
                peak = int(np.argmax(left_hist))
                if left_hist[peak] >= self.histogram_threshold:
                    left_seed = peak
                else:
                    left_seed = min(left_seed, max(mid - 1, 0))

            right_hist = histogram[mid:]
            if right_hist.size > 0:
                peak = int(np.argmax(right_hist)) + mid
                if right_hist[peak - mid] >= self.histogram_threshold:
                    right_seed = peak
                else:
                    right_seed = max(right_seed, mid)

        left_seed = int(np.clip(left_seed, 0, max(width - 1, 0)))
        right_seed = int(np.clip(right_seed, 0, max(width - 1, 0)))
        return left_seed, right_seed, histogram

    def _track_lane_with_sliding_window(self, binary_mask, initial_x):
        height, width = binary_mask.shape
        nonzeroy, nonzerox = binary_mask.nonzero()
        current_x = int(np.clip(initial_x, 0, max(width - 1, 0)))
        window_height = max(1, height // self.nwindows)

        centers = []
        windows = []

        for window in range(self.nwindows - 1, -1, -1):
            win_y_low = window * window_height
            win_y_high = height if window == self.nwindows - 1 else (window + 1) * window_height
            win_x_low = max(0, current_x - self.window_margin)
            win_x_high = min(width, current_x + self.window_margin)

            good_inds = (
                (nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                (nonzerox >= win_x_low) & (nonzerox < win_x_high)
            ).nonzero()[0]

            hit_count = len(good_inds)
            if hit_count >= self.minpix:
                new_center = int(np.mean(nonzerox[good_inds]))
                current_x = int(0.25 * current_x + 0.75 * new_center)
                centers.append(current_x)
            elif hit_count > 0:
                new_center = int(np.mean(nonzerox[good_inds]))
                current_x = int(0.5 * current_x + 0.5 * new_center)
                centers.append(current_x)
            else:
                search_margin = min(width, self.window_margin * 3)
                fallback_x_low = max(0, current_x - search_margin)
                fallback_x_high = min(width, current_x + search_margin)
                fallback_inds = (
                    (nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                    (nonzerox >= fallback_x_low) & (nonzerox < fallback_x_high)
                ).nonzero()[0]
                if len(fallback_inds) > 0:
                    new_center = int(np.mean(nonzerox[fallback_inds]))
                    current_x = int(0.3 * current_x + 0.7 * new_center)
                    centers.append(current_x)

            windows.append((win_x_low, win_y_low, win_x_high, win_y_high, hit_count, current_x))

        return centers, windows

    def _build_debug_view(
        self,
        frame,
        left_windows,
        right_windows,
        lane_center_x,
        left_seed,
        right_seed,
        label,
    ):
        bev_overlay = frame.copy()
        for windows, color in ((left_windows, (255, 0, 0)), (right_windows, (0, 0, 255))):
            for win_x_low, win_y_low, win_x_high, win_y_high, hit_count, _ in windows:
                draw_color = color if hit_count >= self.minpix else (0, 140, 255)
                cv2.rectangle(
                    bev_overlay,
                    (win_x_low, win_y_low),
                    (win_x_high, win_y_high),
                    draw_color,
                    2,
                )

        seed_y = max(bev_overlay.shape[0] - 20, 0)
        cv2.circle(bev_overlay, (left_seed, seed_y), 7, (255, 0, 0), -1)
        cv2.circle(bev_overlay, (right_seed, seed_y), 7, (0, 0, 255), -1)

        if lane_center_x is not None:
            bev_mid_y = bev_overlay.shape[0] // 2
            cv2.circle(bev_overlay, (lane_center_x, bev_mid_y), 8, (0, 255, 0), -1)
            cv2.line(bev_overlay, (lane_center_x, 0), (lane_center_x, bev_overlay.shape[0]), (0, 255, 0), 2)

        reference_x = int(np.clip(self.reference_distance.value, 0, max(bev_overlay.shape[1] - 1, 0)))
        cv2.line(bev_overlay, (reference_x, 0), (reference_x, bev_overlay.shape[0]), (0, 255, 255), 2)
        return self._annotate_panel(bev_overlay, label)

    def timer_callback(self):
        if self.sub_flag:
            if self.debug_sequence.value == 0:
                self.debug_publisher.publish(self.br.cv2_to_imgmsg(self.bev_image, 'bgr8'))
            elif self.debug_sequence.value == 1:
                self.debug_publisher.publish(self.br.cv2_to_imgmsg(self.mask_yellow, 'mono8'))
            else:
                self.debug_publisher.publish(self.br.cv2_to_imgmsg(self.debug_frame, 'bgr8'))

    def image_callback(self, msg):
        self.image_ = self.br.imgmsg_to_cv2(msg, 'bgr8')
        bev_src_points = self._scaled_bev_source_points(self.image_.shape[1], self.image_.shape[0])
        self.bev_image = self.apply_birds_eye_view(self.image_)
        self.roi_ = self.bev_image

        hls = cv2.cvtColor(self.bev_image, cv2.COLOR_BGR2HLS)
        yellow_mask = cv2.inRange(hls, self.yellow_lane_low, self.yellow_lane_high)
        white_mask = cv2.inRange(hls, self.white_lane_low, self.white_lane_high)
        self.mask_yellow = cv2.bitwise_or(yellow_mask, white_mask)
        self.mask_yellow = cv2.morphologyEx(
            self.mask_yellow,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), dtype=np.uint8),
            iterations=1,
        )

        left_seed, right_seed, _ = self._find_two_histogram_peaks(self.mask_yellow)
        left_centers, left_windows = self._track_lane_with_sliding_window(self.mask_yellow, left_seed)
        right_centers, right_windows = self._track_lane_with_sliding_window(self.mask_yellow, right_seed)

        left_x = left_centers[-1] if left_centers else self.last_left_x
        right_x = right_centers[-1] if right_centers else self.last_right_x

        lane_center_x = None
        if left_x is not None and right_x is not None and right_x > left_x:
            self.last_left_x = left_x
            self.last_right_x = right_x
            lane_center_x = int((left_x + right_x) / 2)
            distance_to_ref = float(self.reference_distance.value - lane_center_x)
        else:
            distance_to_ref = 0.0

        bev_window_frame = self._build_debug_view(
            self.bev_image,
            left_windows,
            right_windows,
            lane_center_x,
            left_seed,
            right_seed,
            'BEV + windows',
        )
        if self.debug_sequence.value == 2:
            camera_panel = self._build_camera_bev_panel(self.image_, bev_src_points)
            mask_bgr = cv2.cvtColor(self.mask_yellow, cv2.COLOR_GRAY2BGR)
            mask_window_frame = self._build_debug_view(
                mask_bgr,
                left_windows,
                right_windows,
                lane_center_x,
                left_seed,
                right_seed,
                'Mask + windows',
            )
            self.debug_frame = self._compose_debug_frame(camera_panel, bev_window_frame, mask_window_frame)
        else:
            self.debug_frame = bev_window_frame

        dis = Float32()
        dis.data = distance_to_ref
        self.dis_publisher.publish(dis)

        self.sub_flag = True


def main(args=None):
    rclpy.init(args=args)

    detect_line = DetectLine()
    rclpy.spin(detect_line)

    detect_line.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
