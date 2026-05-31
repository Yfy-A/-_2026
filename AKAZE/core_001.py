import cv2
import numpy as np
 
class RigorousImageStitcher:
    def __init__(self, blend_levels=5):
        """
        初始化拼接器
        :param blend_levels: 拉普拉斯金字塔融合的层数
        """
        self.detector = cv2.AKAZE_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.blend_levels = blend_levels
        self.max_keypoints = 12000

    def _prepare_feature_image(self, img):
        """为特征匹配构造稳定的 8 位灰度图。"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _to_float32(self, img):
        return img.astype(np.float32) / 255.0

    def _extract_and_match(self, img1, img2):
        """内部方法：特征提取与匹配"""
        feature_img1 = self._prepare_feature_image(img1)
        feature_img2 = self._prepare_feature_image(img2)

        kp1 = self.detector.detect(feature_img1, None)
        kp2 = self.detector.detect(feature_img2, None)

        kp1 = sorted(kp1, key=lambda point: point.response, reverse=True)[:self.max_keypoints]
        kp2 = sorted(kp2, key=lambda point: point.response, reverse=True)[:self.max_keypoints]

        kp1, des1 = self.detector.compute(feature_img1, kp1)
        kp2, des2 = self.detector.compute(feature_img2, kp2)

        if des1 is None or des2 is None:
            raise ValueError("特征提取失败，无法计算描述子。")

        # KNN 匹配与 Lowe's Ratio Test
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good_matches = []
        for m, n in matches:
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)

        if len(good_matches) < 4:
            raise ValueError(f"有效匹配点不足，当前仅有 {len(good_matches)} 对。")

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        return src_pts, dst_pts, len(good_matches)

    def _calculate_canvas(self, img1, img2, H):
        """内部方法：计算变换后的图像边界与画布大小"""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
        corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        warped_corners1 = cv2.perspectiveTransform(corners1, H)

        all_corners = np.concatenate((warped_corners1, corners2), axis=0)
        [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

        translation_dist = [-x_min, -y_min]
        H_translation = np.array([[1, 0, translation_dist[0]], 
                                  [0, 1, translation_dist[1]], 
                                  [0, 0, 1]])
        
        canvas_size = (x_max - x_min, y_max - y_min)
        return canvas_size, H_translation.dot(H), translation_dist

    def _compensate_gain(self, warped_img1, warped_img2, img1_mask, img2_mask):
        """在重叠区估计通道增益，减少亮度和色偏差。"""
        overlap_mask = img1_mask & img2_mask
        if not np.any(overlap_mask):
            return warped_img1

        compensated = warped_img1.copy()
        for channel in range(warped_img1.shape[2]):
            src_values = warped_img1[..., channel][overlap_mask]
            dst_values = warped_img2[..., channel][overlap_mask]
            valid = src_values > 1e-6
            if np.count_nonzero(valid) < 128:
                continue

            ratios = dst_values[valid] / src_values[valid]
            gain = np.median(ratios)
            gain = float(np.clip(gain, 0.75, 1.25))
            compensated[..., channel] *= gain

        return np.clip(compensated, 0.0, 1.0)

    def _build_blend_weights(self, img1_mask, img2_mask):
        dist1 = cv2.distanceTransform(img1_mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        dist2 = cv2.distanceTransform(img2_mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

        overlap_mask = img1_mask & img2_mask
        weight1 = np.zeros_like(dist1, dtype=np.float32)
        weight2 = np.zeros_like(dist2, dtype=np.float32)

        only_img1 = img1_mask & ~img2_mask
        only_img2 = img2_mask & ~img1_mask
        weight1[only_img1] = 1.0
        weight2[only_img2] = 1.0

        overlap_sum = dist1 + dist2
        weight1[overlap_mask] = dist1[overlap_mask] / np.maximum(overlap_sum[overlap_mask], 1e-6)
        weight2[overlap_mask] = 1.0 - weight1[overlap_mask]

        weight1 = cv2.GaussianBlur(weight1, (0, 0), sigmaX=5.0, sigmaY=5.0)
        weight2 = cv2.GaussianBlur(weight2, (0, 0), sigmaX=5.0, sigmaY=5.0)
        weight1 *= img1_mask.astype(np.float32)
        weight2 *= img2_mask.astype(np.float32)
        return weight1, weight2

    def _build_gaussian_pyramid(self, img):
        pyramid = [img]
        for _ in range(self.blend_levels):
            pyramid.append(cv2.pyrDown(pyramid[-1]))
        return pyramid

    def _build_laplacian_pyramid(self, img):
        gaussian_pyramid = self._build_gaussian_pyramid(img)
        laplacian_pyramid = []

        for level in range(len(gaussian_pyramid) - 1):
            expanded = cv2.pyrUp(
                gaussian_pyramid[level + 1],
                dstsize=(gaussian_pyramid[level].shape[1], gaussian_pyramid[level].shape[0]),
            )
            laplacian_pyramid.append(gaussian_pyramid[level] - expanded)

        laplacian_pyramid.append(gaussian_pyramid[-1])
        return laplacian_pyramid

    def _prepare_debug_map(self, feature_map, max_edge=640):
        height, width = feature_map.shape[:2]
        scale = min(max_edge / max(height, width), 1.0)
        if scale == 1.0:
            return feature_map.astype(np.float32)

        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        return cv2.resize(feature_map.astype(np.float32), new_size, interpolation=cv2.INTER_AREA)

    def _summarize_blend_debug(self, lap1, lap2, gp_w1, gp_w2, blended_pyramid, overlap_mask):
        overlap_pyramid = self._build_gaussian_pyramid(overlap_mask.astype(np.float32))
        level_summaries = []

        for level_index, (level_lap1, level_lap2, level_w1, level_w2, level_blended, level_overlap) in enumerate(
            zip(lap1, lap2, gp_w1, gp_w2, blended_pyramid, overlap_pyramid)
        ):
            level_mask = level_overlap > 0.01
            if np.any(level_mask):
                ys, xs = np.where(level_mask)
                y_min, y_max = int(ys.min()), int(ys.max()) + 1
                x_min, x_max = int(xs.min()), int(xs.max()) + 1
            else:
                y_min, y_max = 0, level_overlap.shape[0]
                x_min, x_max = 0, level_overlap.shape[1]

            lap1_energy = np.mean(np.abs(level_lap1), axis=2)[y_min:y_max, x_min:x_max]
            lap2_energy = np.mean(np.abs(level_lap2), axis=2)[y_min:y_max, x_min:x_max]
            blended_energy = np.mean(np.abs(level_blended), axis=2)[y_min:y_max, x_min:x_max]
            weight1_crop = level_w1[y_min:y_max, x_min:x_max]
            weight2_crop = level_w2[y_min:y_max, x_min:x_max]
            mask_crop = level_mask[y_min:y_max, x_min:x_max]

            valid_mask = mask_crop if np.any(mask_crop) else np.ones_like(mask_crop, dtype=bool)

            level_summaries.append(
                {
                    "level": level_index,
                    "shape": tuple(int(value) for value in level_lap1.shape[:2]),
                    "laplacian_img1": self._prepare_debug_map(lap1_energy),
                    "laplacian_img2": self._prepare_debug_map(lap2_energy),
                    "blended_laplacian": self._prepare_debug_map(blended_energy),
                    "weight_img1": self._prepare_debug_map(weight1_crop),
                    "weight_img2": self._prepare_debug_map(weight2_crop),
                    "mask": self._prepare_debug_map(mask_crop.astype(np.float32)),
                    "stats": {
                        "img1_energy_mean": float(lap1_energy[valid_mask].mean()),
                        "img2_energy_mean": float(lap2_energy[valid_mask].mean()),
                        "blended_energy_mean": float(blended_energy[valid_mask].mean()),
                        "img1_weight_mean": float(weight1_crop[valid_mask].mean()),
                        "img2_weight_mean": float(weight2_crop[valid_mask].mean()),
                    },
                }
            )

        return level_summaries

    def _multiband_blend(self, warped_img1, warped_img2, img1_mask, img2_mask, return_debug=False):
        """归一化多带融合，避免黑底和无符号整型带来的灰雾。"""
        weight1, weight2 = self._build_blend_weights(img1_mask, img2_mask)

        lap1 = self._build_laplacian_pyramid(warped_img1)
        lap2 = self._build_laplacian_pyramid(warped_img2)
        gp_w1 = self._build_gaussian_pyramid(weight1)
        gp_w2 = self._build_gaussian_pyramid(weight2)

        blended_pyramid = []
        for l1, l2, w1, w2 in zip(lap1, lap2, gp_w1, gp_w2):
            w1 = w1[..., None]
            w2 = w2[..., None]

            weight_sum = np.maximum(w1 + w2, 1e-6)
            blended = (l1 * w1 + l2 * w2) / weight_sum
            blended_pyramid.append(blended)

        reconstruction = blended_pyramid[-1]
        for level in range(len(blended_pyramid) - 2, -1, -1):
            reconstruction = cv2.pyrUp(
                reconstruction,
                dstsize=(blended_pyramid[level].shape[1], blended_pyramid[level].shape[0]),
            )
            reconstruction += blended_pyramid[level]

        valid_union = (img1_mask | img2_mask).astype(np.float32)[..., None]
        reconstruction *= valid_union
        reconstruction = np.clip(reconstruction, 0.0, 1.0)

        if not return_debug:
            return reconstruction

        debug_info = self._summarize_blend_debug(lap1, lap2, gp_w1, gp_w2, blended_pyramid, img1_mask & img2_mask)
        return reconstruction, debug_info

    def process(self, img1, img2, return_details=False):
        """
        外部调用的核心执行接口
        """
        # 1. 提取与匹配
        src_pts, dst_pts, match_count = self._extract_and_match(img1, img2)

        # 2. 计算单应性矩阵 (使用最新的 MAGSAC++ 算法)
        H, status = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 3.0)
        if H is None:
            raise ValueError("单应性矩阵估计失败。")

        projected_points = cv2.perspectiveTransform(src_pts, H)
        reprojection_errors = np.linalg.norm((projected_points - dst_pts).reshape(-1, 2), axis=1)
        inlier_mask = status.ravel().astype(bool) if status is not None else np.zeros(match_count, dtype=bool)

        # 3. 计算画布与位移
        canvas_size, H_new, translation_dist = self._calculate_canvas(img1, img2, H)

        img1_float = self._to_float32(img1)
        img2_float = self._to_float32(img2)

        # 4. 透视变换 (Image Warping)
        warped_img1 = cv2.warpPerspective(img1_float, H_new, canvas_size)
        
        warped_img2 = np.zeros_like(warped_img1, dtype=np.float32)
        ty, tx = translation_dist[1], translation_dist[0]
        h2, w2 = img2.shape[:2]
        warped_img2[ty:ty+h2, tx:tx+w2] = img2_float

        # 5. 生成融合 Mask
        img1_mask = cv2.warpPerspective(
            np.full(img1.shape[:2], 255, dtype=np.uint8),
            H_new,
            canvas_size,
            flags=cv2.INTER_NEAREST,
        ) > 0
        img2_mask = np.zeros(canvas_size[::-1], dtype=bool)
        img2_mask[ty:ty+h2, tx:tx+w2] = True

        warped_img1 = self._compensate_gain(warped_img1, warped_img2, img1_mask, img2_mask)

        # 6. 多频段融合
        stitched_image, blend_debug = self._multiband_blend(warped_img1, warped_img2, img1_mask, img2_mask, return_debug=True)
        stitched_uint8 = np.clip(stitched_image * 255.0, 0, 255).astype(np.uint8)

        if not return_details:
            return stitched_uint8

        details = {
            "match_count": match_count,
            "inlier_count": int(status.sum()) if status is not None else 0,
            "matched_src_points": src_pts.reshape(-1, 2),
            "matched_dst_points": dst_pts.reshape(-1, 2),
            "inlier_mask": inlier_mask,
            "reprojection_errors": reprojection_errors,
            "homography": H,
            "translated_homography": H_new,
            "canvas_size": tuple(int(value) for value in canvas_size),
            "translation_dist": tuple(int(value) for value in translation_dist),
            "warped_img1": np.clip(warped_img1 * 255.0, 0, 255).astype(np.uint8),
            "warped_img2": np.clip(warped_img2 * 255.0, 0, 255).astype(np.uint8),
            "img1_mask": img1_mask,
            "img2_mask": img2_mask,
            "overlap_mask": img1_mask & img2_mask,
            "blend_debug": blend_debug,
        }
        return stitched_uint8, details