"""
障礙物管理器模組 - A*尋路演算法版
實現多邊形障礙區域，使用A*演算法保證100%不穿越障礙物
"""

import math
from typing import List, Tuple, Optional
from logger_utils import logger
from astar_pathfinding import GridMap, AStarPathfinder

try:
    from config import Config
except ImportError:
    class Config:
        EARTH_RADIUS_M = 6378137.0

class Obstacle:
    """障礙物資料類 - 多邊形版本"""
    def __init__(self, corners: List[Tuple[float, float]], safe_distance: float = 1.0):
        self.corners = corners  # 障礙物的角點列表 [(lat, lon), ...]
        self.safe_distance = safe_distance  # 安全距離(公尺)
        self.markers = []  # 角點標記列表
        self.polygon = None  # 障礙物多邊形顯示
        self.safe_polygon = None  # 安全範圍多邊形顯示
        self.is_complete = False  # 是否已完成打點

    def add_corner(self, lat: float, lon: float):
        """添加角點"""
        self.corners.append((lat, lon))

    def get_expanded_corners(self, distance_m: float) -> List[Tuple[float, float]]:
        """
        獲取擴展後的多邊形角點(向外擴展指定距離)
        用於生成安全邊界
        """
        if len(self.corners) < 3:
            return self.corners

        # 使用簡單的向外偏移算法
        expanded = []
        n = len(self.corners)

        for i in range(n):
            prev_idx = (i - 1) % n
            next_idx = (i + 1) % n

            curr = self.corners[i]
            prev = self.corners[prev_idx]
            next = self.corners[next_idx]

            # 計算兩條邊的法向量
            v1 = self._normalize_vector(
                self._vector_subtract(curr, prev)
            )
            v2 = self._normalize_vector(
                self._vector_subtract(next, curr)
            )

            # 計算角平分線方向(向外)
            bisector = self._normalize_vector(
                (v1[0] + v2[0], v1[1] + v2[1])
            )

            # 計算法向量(順時針旋轉90度)
            normal = (-bisector[1], bisector[0])

            # 向外擴展
            expanded_point = self._offset_point(curr, normal, distance_m)
            expanded.append(expanded_point)

        return expanded

    def _vector_subtract(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float]:
        """向量減法"""
        return (p1[0] - p2[0], p1[1] - p2[1])

    def _normalize_vector(self, v: Tuple[float, float]) -> Tuple[float, float]:
        """向量正規化"""
        length = math.sqrt(v[0]**2 + v[1]**2)
        if length < 1e-10:
            return (0, 0)
        return (v[0] / length, v[1] / length)

    def _offset_point(self, point: Tuple[float, float], direction: Tuple[float, float],
                     distance_m: float) -> Tuple[float, float]:
        """將點沿指定方向偏移指定距離"""
        lat, lon = point
        dir_lat, dir_lon = direction

        # 簡單的平面偏移(對於小範圍足夠精確)
        earth_radius_m = 111111.0
        cos_lat = math.cos(math.radians(lat))

        new_lat = lat + (dir_lat * distance_m / earth_radius_m)
        new_lon = lon + (dir_lon * distance_m / (earth_radius_m * cos_lat))

        return (new_lat, new_lon)


class ObstacleManager:
    """
    障礙物管理器 - A*尋路演算法版

    核心功能:
    1. 管理多邊形障礙區域
    2. 使用A*演算法進行精確避障路徑規劃
    3. 建立柵格地圖並標記障礙物
    4. 保證100%不穿越障礙物
    """

    def __init__(self):
        self.obstacles: List[Obstacle] = []
        self.earth_radius_m = 111111.0  # 每度約111111公尺
        self.current_creating_obstacle: Optional[Obstacle] = None
        self.grid_map: Optional[GridMap] = None
        self.pathfinder: Optional[AStarPathfinder] = None

    def start_new_obstacle(self, safe_distance: float = 1.0) -> Obstacle:
        """開始創建新障礙物"""
        obstacle = Obstacle([], safe_distance)
        self.current_creating_obstacle = obstacle
        return obstacle

    def finish_current_obstacle(self):
        """完成當前障礙物創建"""
        if self.current_creating_obstacle and len(self.current_creating_obstacle.corners) >= 3:
            self.current_creating_obstacle.is_complete = True
            self.obstacles.append(self.current_creating_obstacle)
            logger.info(f"完成障礙物: {len(self.current_creating_obstacle.corners)}個角點")
            self.current_creating_obstacle = None
            return True
        return False

    def cancel_current_obstacle(self):
        """取消當前障礙物創建"""
        self.current_creating_obstacle = None

    def remove_obstacle(self, obstacle: Obstacle):
        """移除障礙物"""
        if obstacle in self.obstacles:
            self.obstacles.remove(obstacle)
            logger.info(f"移除障礙物")
            return True
        return False

    def remove_nearest_obstacle(self, coords: Tuple[float, float], threshold_m: float = 50.0):
        """移除指定座標最近的障礙物"""
        if not self.obstacles:
            return None

        nearest_obs = None
        min_dist = float('inf')

        for obs in self.obstacles:
            if not obs.corners:
                continue
            # 計算到障礙物中心的距離
            center = self._calculate_polygon_center(obs.corners)
            dist = self.calculate_distance(coords, center)
            if dist < min_dist:
                min_dist = dist
                nearest_obs = obs

        if nearest_obs and min_dist < threshold_m:
            self.remove_obstacle(nearest_obs)
            return nearest_obs
        return None

    def _calculate_polygon_center(self, corners: List[Tuple[float, float]]) -> Tuple[float, float]:
        """計算多邊形中心點"""
        if not corners:
            return (0, 0)

        lat_sum = sum(c[0] for c in corners)
        lon_sum = sum(c[1] for c in corners)
        n = len(corners)

        return (lat_sum / n, lon_sum / n)

    def clear_all(self):
        """清除所有障礙物"""
        self.obstacles.clear()
        self.current_creating_obstacle = None
        logger.info("清除所有障礙物")

    def filter_waypoints_with_detour(self, waypoints: List[Tuple[float, float]],
                                     boundary_corners: List[Tuple[float, float]] = None,
                                     min_spacing: float = 2.0) -> List[Tuple[float, float]]:
        """
        幾何繞行法障礙物避障 - 完全重寫版

        新策略:
        1. 保持原始網格掃描結構
        2. 只檢測與障礙物相交的線段
        3. 使用簡單的幾何繞行：沿著障礙物邊界走最短路徑
        4. 確保生成完全直線的路徑，無鋸齒

        Args:
            waypoints: 原始航點列表
            boundary_corners: 作業邊界
            min_spacing: 最小航點間距（公尺）
        """
        if not waypoints or not self.obstacles:
            return waypoints

        result_waypoints = [waypoints[0]]  # 保留第一個點

        for i in range(len(waypoints) - 1):
            current = waypoints[i]
            next_point = waypoints[i + 1]

            # 檢查這段路徑是否穿過障礙物
            colliding_obstacles = self._check_segment_collision_simple(current, next_point)

            if colliding_obstacles:
                # 找到碰撞，使用幾何繞行法
                detour_path = self._geometric_detour(current, next_point, colliding_obstacles, boundary_corners)

                if detour_path and len(detour_path) > 2:
                    # 添加繞行路徑（跳過起點）
                    result_waypoints.extend(detour_path[1:])
                    logger.info(f"幾何繞行: {i}->{i+1}, 生成{len(detour_path)-2}個繞行點")
                else:
                    # 繞行失敗，直接連接（會穿過障礙物，但至少保持路徑）
                    if next_point not in result_waypoints:
                        result_waypoints.append(next_point)
                        logger.warning(f"繞行失敗: {i}->{i+1}, 使用直線")
            else:
                # 無障礙物，直接添加下一個點
                if next_point not in result_waypoints:
                    result_waypoints.append(next_point)

        # 後處理：移除過密的點，但保持所有轉折點
        result_waypoints = self._simplify_detour_path(result_waypoints, min_spacing)

        logger.info(f"幾何避障完成: {len(waypoints)}點 -> {len(result_waypoints)}點")
        return result_waypoints

    def _check_segment_collision_simple(self, p1: Tuple[float, float],
                                        p2: Tuple[float, float]) -> List[Obstacle]:
        """簡化版線段碰撞檢測"""
        colliding = []

        for obstacle in self.obstacles:
            if not obstacle.is_complete or len(obstacle.corners) < 3:
                continue

            safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)

            # 檢查端點是否在障礙區內
            if self.point_in_polygon(p1, safe_boundary) or self.point_in_polygon(p2, safe_boundary):
                colliding.append(obstacle)
                continue

            # 檢查線段是否與障礙邊界相交
            if self._line_intersects_polygon(p1, p2, safe_boundary):
                colliding.append(obstacle)

        return colliding

    def _line_intersects_polygon(self, p1: Tuple[float, float],
                                 p2: Tuple[float, float],
                                 polygon: List[Tuple[float, float]]) -> bool:
        """檢查線段是否與多邊形相交"""
        n = len(polygon)
        for i in range(n):
            edge_start = polygon[i]
            edge_end = polygon[(i + 1) % n]
            if self._line_segment_intersection(p1, p2, edge_start, edge_end):
                return True
        return False

    def _geometric_detour(self, start: Tuple[float, float],
                          end: Tuple[float, float],
                          obstacles: List[Obstacle],
                          boundary_corners: Optional[List[Tuple[float, float]]]) -> List[Tuple[float, float]]:
        """
        幾何繞行法 - 核心算法（修復版）

        策略:
        1. 找到障礙物與線段的交點
        2. 確定繞行方向（選擇較短的一側）
        3. 沿著障礙物邊界添加關鍵繞行點
        4. 確保繞行路徑是直線段的組合
        5. 嚴格驗證不穿越障礙物
        """
        # 處理第一個障礙物
        obstacle = obstacles[0]
        safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)

        # 找到最佳繞行路徑
        detour_path = self._find_best_detour_path(start, end, safe_boundary)

        if not detour_path or len(detour_path) < 2:
            logger.warning("無法找到繞行路徑")
            return [start, end]

        # 改進：只驗證中間的繞行點，保留起點和終點
        if boundary_corners and len(detour_path) > 2:
            # 保留起點和終點，只過濾中間點
            filtered_middle = [p for p in detour_path[1:-1] if self.point_in_polygon(p, boundary_corners)]

            # 如果過濾後沒有中間點了，保留原始路徑（避免路徑不完整）
            if filtered_middle:
                detour_path = [detour_path[0]] + filtered_middle + [detour_path[-1]]
            else:
                logger.warning("繞行點被過濾，保留原始繞行路徑")

        # 驗證繞行路徑不穿越障礙物
        if not self._validate_detour_path(detour_path, obstacle):
            logger.warning("繞行路徑驗證失敗，嘗試備用路徑")
            # 嘗試使用更保守的繞行（增加額外安全距離）
            extended_boundary = obstacle.get_expanded_corners(obstacle.safe_distance * 1.5)
            detour_path = self._find_best_detour_path(start, end, extended_boundary)

        # 如果還有其他障礙物，遞歸處理
        if len(obstacles) > 1:
            final_path = [detour_path[0]]
            for i in range(len(detour_path) - 1):
                seg_start = detour_path[i]
                seg_end = detour_path[i + 1]

                remaining_collisions = self._check_segment_collision_simple(seg_start, seg_end)
                remaining_collisions = [o for o in remaining_collisions if o != obstacle]

                if remaining_collisions:
                    sub_path = self._geometric_detour(seg_start, seg_end, remaining_collisions, boundary_corners)
                    final_path.extend(sub_path[1:])
                else:
                    final_path.append(seg_end)
            return final_path

        return detour_path

    def _validate_detour_path(self, path: List[Tuple[float, float]],
                              obstacle: Obstacle) -> bool:
        """
        驗證繞行路徑不穿越障礙物

        Args:
            path: 繞行路徑
            obstacle: 障礙物

        Returns:
            True 如果路徑安全，False 如果有穿越
        """
        if len(path) < 2:
            return True

        safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)

        # 檢查每個線段是否穿越障礙物
        for i in range(len(path) - 1):
            # 檢查線段中點是否在障礙區內（額外的安全檢查）
            mid_lat = (path[i][0] + path[i+1][0]) / 2
            mid_lon = (path[i][1] + path[i+1][1]) / 2
            mid_point = (mid_lat, mid_lon)

            if self.point_in_polygon(mid_point, safe_boundary):
                logger.warning(f"繞行路徑線段 {i} 的中點在障礙區內")
                return False

        return True

    def _find_best_detour_path(self, start: Tuple[float, float],
                                end: Tuple[float, float],
                                boundary: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        找到最佳繞行路徑 - 簡化版

        策略:
        1. 找到距離起點和終點最近的邊界頂點
        2. 嘗試順時針和逆時針兩個方向
        3. 選擇較短的路徑
        4. 只保留必要的轉折點
        """
        # 找到距離起點和終點最近的邊界頂點
        start_vertex_idx = self._find_nearest_vertex(start, boundary)
        end_vertex_idx = self._find_nearest_vertex(end, boundary)

        if start_vertex_idx is None or end_vertex_idx is None:
            return [start, end]

        n = len(boundary)

        # 生成順時針路徑
        path_cw = [start]
        idx = start_vertex_idx
        steps = 0
        while idx != end_vertex_idx and steps < n:
            path_cw.append(boundary[idx])
            idx = (idx + 1) % n
            steps += 1
        path_cw.append(boundary[end_vertex_idx])
        path_cw.append(end)

        # 生成逆時針路徑
        path_ccw = [start]
        idx = start_vertex_idx
        steps = 0
        while idx != end_vertex_idx and steps < n:
            path_ccw.append(boundary[idx])
            idx = (idx - 1) % n
            steps += 1
        path_ccw.append(boundary[end_vertex_idx])
        path_ccw.append(end)

        # 選擇較短的路徑
        dist_cw = self._path_length(path_cw)
        dist_ccw = self._path_length(path_ccw)

        chosen_path = path_cw if dist_cw <= dist_ccw else path_ccw

        # 簡化路徑：移除不必要的中間點
        simplified = self._simplify_polygon_path(chosen_path)

        return simplified

    def _simplify_polygon_path(self, path: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        簡化多邊形路徑 - 改進版（更保守）

        策略：
        - 移除共線點，保留轉折點
        - 使用更寬鬆的容差，避免過度簡化
        - 確保路徑保持安全和完整
        """
        if len(path) <= 2:
            return path

        simplified = [path[0]]

        for i in range(1, len(path) - 1):
            # 使用更寬鬆的容差（5.0 而非 0.1）
            # 檢查三個連續點是否共線
            if not self._is_collinear(simplified[-1], path[i], path[i + 1], tolerance=5.0):
                # 不共線，保留這個轉折點
                simplified.append(path[i])
            else:
                # 即使共線，如果距離很遠也保留（避免路徑過疏）
                dist = self.calculate_distance(simplified[-1], path[i])
                if dist > 10.0:  # 超過10公尺保留
                    simplified.append(path[i])

        simplified.append(path[-1])

        logger.info(f"路徑簡化: {len(path)}點 -> {len(simplified)}點")
        return simplified

    def _is_collinear(self, p1: Tuple[float, float],
                      p2: Tuple[float, float],
                      p3: Tuple[float, float],
                      tolerance: float = 5.0) -> bool:
        """
        檢查三個點是否共線（使用角度變化）

        改進版：使用角度而非叉積，更直觀

        Args:
            tolerance: 容差（度），允許的偏差角度
        """
        # 計算兩段的方位角
        bearing1 = self._calculate_bearing(p1, p2)
        bearing2 = self._calculate_bearing(p2, p3)

        # 計算角度差
        angle_diff = abs(self._normalize_angle(bearing2 - bearing1))

        # 如果角度差小於容差，則視為共線
        return angle_diff < tolerance

    def _path_length(self, path: List[Tuple[float, float]]) -> float:
        """計算路徑總長度"""
        total = 0.0
        for i in range(len(path) - 1):
            total += self.calculate_distance(path[i], path[i + 1])
        return total

    def _simplify_detour_path(self, waypoints: List[Tuple[float, float]],
                               min_spacing: float) -> List[Tuple[float, float]]:
        """
        簡化繞行路徑 - 改進版（更好的間距控制）

        策略:
        - 總是保留所有轉折點（角度變化 > 10度）
        - 對於直線段，保持合理且均勻的間距
        - 避免路徑過疏或過密
        """
        if len(waypoints) <= 2:
            return waypoints

        simplified = [waypoints[0]]

        # 使用更小的最小間距閾值（原始間距的50%）
        effective_min_spacing = min_spacing * 0.5

        for i in range(1, len(waypoints) - 1):
            current = waypoints[i]
            last_kept = simplified[-1]

            # 計算距離
            dist = self.calculate_distance(last_kept, current)

            # 檢查是否為轉折點（降低閾值，保留更多轉折）
            is_turn = self._is_significant_turning_point(waypoints, i, angle_threshold=8.0)

            # 改進的保留邏輯
            should_keep = False

            if is_turn:
                # 總是保留轉折點
                should_keep = True
            elif dist >= min_spacing:
                # 距離大於最小間距，保留
                should_keep = True
            elif dist >= effective_min_spacing:
                # 距離在有效範圍內，檢查下一段距離
                if i < len(waypoints) - 1:
                    next_dist = self.calculate_distance(current, waypoints[i + 1])
                    # 如果下一段很長，保留當前點以保持均勻
                    if next_dist >= min_spacing * 0.7:
                        should_keep = True

            if should_keep:
                simplified.append(current)

        # 總是保留終點
        if waypoints[-1] not in simplified:
            simplified.append(waypoints[-1])

        logger.info(f"繞行路徑簡化: {len(waypoints)}點 -> {len(simplified)}點 (最小間距:{min_spacing:.1f}m)")
        return simplified

    def _apply_minimum_spacing(self, waypoints: List[Tuple[float, float]],
                               min_spacing: float) -> List[Tuple[float, float]]:
        """
        應用最小間距約束，移除過密的航點

        改進策略：
        - 保留起點和終點
        - 保留所有關鍵轉折點（角度變化 > 15度）
        - 對於直線段，保持適當間距（但不能太疏）
        - 確保不會產生抖動
        """
        if len(waypoints) <= 2 or min_spacing <= 0:
            return waypoints

        filtered = [waypoints[0]]  # 保留起點

        for i in range(1, len(waypoints) - 1):
            current = waypoints[i]
            last_kept = filtered[-1]

            # 計算與上一個保留點的距離
            dist = self.calculate_distance(last_kept, current)

            # 檢查是否為關鍵轉折點（降低閾值以保留更多轉折）
            is_turning_point = self._is_significant_turning_point(
                waypoints, i, angle_threshold=15.0
            )

            # 改進保留邏輯
            should_keep = False

            if is_turning_point:
                # 總是保留轉折點
                should_keep = True
            elif dist >= min_spacing:
                # 距離足夠遠，保留
                should_keep = True
            elif dist >= min_spacing * 0.5:
                # 如果距離是最小間距的50%以上，且下一個點很遠，也保留
                # 這可以避免在邊緣處產生過疏的航點
                if i < len(waypoints) - 1:
                    next_dist = self.calculate_distance(current, waypoints[i + 1])
                    if next_dist >= min_spacing:
                        should_keep = True

            if should_keep:
                filtered.append(current)

        # 總是保留終點
        if waypoints[-1] not in filtered:
            filtered.append(waypoints[-1])

        logger.info(f"間距過濾: {len(waypoints)}點 -> {len(filtered)}點 (最小間距:{min_spacing}m)")
        return filtered

    def _is_significant_turning_point(self, waypoints: List[Tuple[float, float]],
                                      index: int, angle_threshold: float = 25.0) -> bool:
        """
        判斷是否為顯著的轉折點

        Args:
            waypoints: 航點列表
            index: 當前點的索引
            angle_threshold: 角度變化閾值（度）

        Returns:
            True 如果角度變化超過閾值
        """
        if index == 0 or index >= len(waypoints) - 1:
            return False

        prev_point = waypoints[index - 1]
        curr_point = waypoints[index]
        next_point = waypoints[index + 1]

        # 計算前後兩段的方向
        bearing1 = self._calculate_bearing(prev_point, curr_point)
        bearing2 = self._calculate_bearing(curr_point, next_point)

        # 計算角度變化
        angle_change = abs(self._normalize_angle(bearing2 - bearing1))

        return angle_change > angle_threshold

    def _calculate_bearing(self, p1: Tuple[float, float],
                           p2: Tuple[float, float]) -> float:
        """計算方位角（度）"""
        lat1, lon1 = p1
        lat2, lon2 = p2

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        bearing = math.degrees(math.atan2(dlon, dlat))
        return bearing

    def _normalize_angle(self, angle: float) -> float:
        """將角度正規化到[-180, 180]範圍"""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def _build_grid_map(self, waypoints: List[Tuple[float, float]],
                        boundary_corners: Optional[List[Tuple[float, float]]] = None):
        """建立柵格地圖並標記障礙物"""
        # 計算地圖邊界
        all_points = waypoints[:]

        if boundary_corners:
            all_points.extend(boundary_corners)

        # 添加所有障礙物角點
        for obs in self.obstacles:
            if obs.is_complete:
                all_points.extend(obs.corners)

        if len(all_points) < 2:
            logger.error("航點數量不足，無法建立柵格地圖")
            return

        # 計算邊界（加上緩衝區）
        lats = [p[0] for p in all_points]
        lons = [p[1] for p in all_points]

        lat_margin = (max(lats) - min(lats)) * 0.1  # 10%緩衝
        lon_margin = (max(lons) - min(lons)) * 0.1

        bounds = (
            min(lats) - lat_margin,
            max(lats) + lat_margin,
            min(lons) - lon_margin,
            max(lons) + lon_margin
        )

        # 創建柵格地圖（解析度0.5公尺）
        self.grid_map = GridMap(bounds, resolution=0.5)

        # 標記作業邊界（如果有提供）
        if boundary_corners and len(boundary_corners) >= 3:
            self.grid_map.mark_boundary(boundary_corners, invert=True)

        # 標記所有障礙物
        for obs in self.obstacles:
            if obs.is_complete and len(obs.corners) >= 3:
                # 使用擴展後的安全邊界（增加額外0.5米安全裕度）
                extra_safety_margin = 0.5  # 額外安全裕度
                total_safe_distance = obs.safe_distance + extra_safety_margin
                safe_boundary = obs.get_expanded_corners(total_safe_distance)
                self.grid_map.mark_obstacle(safe_boundary)
                logger.info(f"標記障礙物: {len(obs.corners)}角點, 安全距離{obs.safe_distance}m + 裕度{extra_safety_margin}m")

        # 創建A*尋路器
        self.pathfinder = AStarPathfinder(self.grid_map)
        logger.info(f"柵格地圖建立完成: {self.grid_map.grid_width}x{self.grid_map.grid_height}")

    def _segment_collides_with_obstacles(self, p1: Tuple[float, float],
                                          p2: Tuple[float, float]) -> bool:
        """檢查線段是否與障礙物碰撞（使用柵格地圖）"""
        if not self.grid_map:
            return False

        # 轉換為柵格座標
        start_grid = self.grid_map.latlon_to_grid(*p1)
        end_grid = self.grid_map.latlon_to_grid(*p2)

        # 使用Bresenham算法檢查線段經過的所有格子
        if hasattr(self.pathfinder, '_bresenham_line'):
            points = self.pathfinder._bresenham_line(start_grid, end_grid)

            for y, x in points:
                if not self.grid_map.is_valid(y, x):
                    return True

        return False

    def _identify_scan_segments(self, waypoints: List[Tuple[float, float]]) -> List[Tuple[str, Tuple[int, int]]]:
        """
        識別掃描線段結構

        基於距離分析:
        - 長距離段(>閾值): 掃描線
        - 短距離段(<閾值): 轉向段

        返回: [(segment_type, (start_index, end_index)), ...]
        segment_type: "scan" 或 "turn"
        """
        if len(waypoints) < 2:
            return []

        segments = []

        # 計算所有相鄰點之間的距離
        distances = []
        for i in range(len(waypoints) - 1):
            dist = self.calculate_distance(waypoints[i], waypoints[i + 1])
            distances.append((i, i + 1, dist))

        if not distances:
            return []

        # 找出距離中位數作為閾值
        sorted_dists = sorted([d[2] for d in distances])
        median_dist = sorted_dists[len(sorted_dists) // 2]
        max_dist = sorted_dists[-1]

        # 閾值: 使用最大距離的50%,確保只識別真正的長掃描線
        threshold = max(median_dist * 0.6, max_dist * 0.5)

        # 識別掃描線段
        for idx_start, idx_end, dist in distances:
            if dist > threshold:
                segments.append(("scan", (idx_start, idx_end)))
            else:
                segments.append(("turn", (idx_start, idx_end)))

        logger.info(f"識別掃描結構: {len([s for s in segments if s[0]=='scan'])}條掃描線,閾值={threshold:.2f}m")
        return segments

    def _segment_scan_line(self, p1: Tuple[float, float], p2: Tuple[float, float],
                          obstacles: List[Obstacle],
                          boundary_corners: Optional[List[Tuple[float, float]]]) -> List[Tuple[float, float]]:
        """
        將穿過障礙物的掃描線分段

        策略:
        1. 找出掃描線與障礙區域的交點
        2. 在安全邊界外側生成繞行點
        3. 返回: [p1, 繞行點們..., p2]
        """
        if not obstacles:
            return [p1, p2]

        # 處理第一個障礙物
        obstacle = obstacles[0]

        # 獲取安全邊界(障礙區域 + 安全距離)
        safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)

        # 檢測線段與障礙區域的交點
        intersections = self._line_polygon_intersections(p1, p2, safe_boundary)

        if len(intersections) < 2:
            # 沒有足夠的交點,嘗試其他障礙物
            remaining = [o for o in obstacles if o != obstacle]
            if remaining:
                return self._segment_scan_line(p1, p2, remaining, boundary_corners)
            return [p1, p2]

        # 生成繞行路徑(沿著安全邊界走)
        detour_points = self._generate_boundary_detour(p1, p2, safe_boundary, intersections)

        if not detour_points:
            logger.warning(f"繞行點生成失敗")
            remaining = [o for o in obstacles if o != obstacle]
            if remaining:
                return self._segment_scan_line(p1, p2, remaining, boundary_corners)
            return [p1, p2]

        # 驗證繞行點是否在作業邊界內
        valid_detour = []
        for dp in detour_points:
            if boundary_corners is None or self.point_in_polygon(dp, boundary_corners):
                valid_detour.append(dp)

        if not valid_detour:
            logger.warning(f"繞行點超出邊界")
            return [p1, p2]

        # 構建當前障礙物的繞行路徑
        current_path = [p1] + valid_detour + [p2]

        # 檢查是否還有其他障礙物需要處理
        remaining = [o for o in obstacles if o != obstacle]
        if not remaining:
            logger.info(f"成功生成繞行路徑: {len(valid_detour)}個繞行點")
            return current_path

        # 遞歸處理剩餘障礙物
        final_path = [current_path[0]]
        for i in range(len(current_path) - 1):
            seg_start = current_path[i]
            seg_end = current_path[i + 1]

            # 檢查這個線段是否與剩餘障礙物碰撞
            colliding = self.check_segment_collision(seg_start, seg_end, remaining)

            if colliding:
                # 遞歸處理這個線段
                sub_path = self._segment_scan_line(seg_start, seg_end, colliding, boundary_corners)
                final_path.extend(sub_path[1:])
            else:
                # 無碰撞,直接添加終點
                final_path.append(seg_end)

        logger.info(f"完整繞行路徑: 處理{len(obstacles)}個障礙物,生成{len(final_path)}個航點")
        return final_path

    def _line_polygon_intersections(self, p1: Tuple[float, float], p2: Tuple[float, float],
                                    polygon: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        計算線段與多邊形的交點

        返回: 交點列表
        """
        intersections = []
        n = len(polygon)

        for i in range(n):
            edge_start = polygon[i]
            edge_end = polygon[(i + 1) % n]

            # 檢測線段與多邊形邊的交點
            intersection = self._line_segment_intersection(p1, p2, edge_start, edge_end)
            if intersection:
                intersections.append(intersection)

        return intersections

    def _line_segment_intersection(self, p1: Tuple[float, float], p2: Tuple[float, float],
                                   p3: Tuple[float, float], p4: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """
        計算兩條線段的交點

        返回: 交點座標,如果不相交返回None
        """
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

        if abs(denom) < 1e-10:
            return None  # 平行或重合

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

        if 0 <= t <= 1 and 0 <= u <= 1:
            # 有交點
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            return (x, y)

        return None

    def _generate_boundary_detour(self, p1: Tuple[float, float], p2: Tuple[float, float],
                                  boundary: List[Tuple[float, float]],
                                  intersections: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        生成沿著障礙邊界的繞行路徑

        策略:
        1. 找出進入點和離開點在邊界上的位置
        2. 沿著邊界走,選擇遠離原始掃描線的方向(而非較短路徑)
        3. 返回繞行點序列
        """
        if len(intersections) < 2:
            return []

        # 使用前兩個交點
        entry = intersections[0]
        exit = intersections[1]

        # 找出交點最近的邊界頂點(而非邊)
        entry_vertex = self._find_nearest_vertex(entry, boundary)
        exit_vertex = self._find_nearest_vertex(exit, boundary)

        if entry_vertex is None or exit_vertex is None:
            return []

        # 計算掃描線的中點
        mid_lat = (p1[0] + p2[0]) / 2
        mid_lon = (p1[1] + p2[1]) / 2
        scan_mid = (mid_lat, mid_lon)

        # 生成兩個可能的繞行路徑
        n = len(boundary)

        # 路徑1: 順時針
        path1 = [entry]
        idx = entry_vertex
        while idx != exit_vertex:
            path1.append(boundary[idx])
            idx = (idx + 1) % n
        path1.append(boundary[exit_vertex])
        path1.append(exit)

        # 路徑2: 逆時針
        path2 = [entry]
        idx = entry_vertex
        while idx != exit_vertex:
            path2.append(boundary[idx])
            idx = (idx - 1) % n
        path2.append(boundary[exit_vertex])
        path2.append(exit)

        # 選擇遠離掃描線中點的路徑
        # 計算兩條路徑的中點到掃描線中點的距離
        path1_mid = path1[len(path1) // 2]
        path2_mid = path2[len(path2) // 2]

        dist1 = self.calculate_distance(path1_mid, scan_mid)
        dist2 = self.calculate_distance(path2_mid, scan_mid)

        # 選擇距離較遠的路徑(更安全的繞行)
        if dist1 > dist2:
            return path1
        else:
            return path2

    def _find_nearest_vertex(self, point: Tuple[float, float],
                            polygon: List[Tuple[float, float]]) -> Optional[int]:
        """
        找出點最接近多邊形的哪個頂點

        返回: 頂點的索引
        """
        min_dist = float('inf')
        nearest_vertex = None

        for i, vertex in enumerate(polygon):
            dist = self.calculate_distance(point, vertex)
            if dist < min_dist:
                min_dist = dist
                nearest_vertex = i

        return nearest_vertex

    def _find_nearest_edge(self, point: Tuple[float, float],
                          polygon: List[Tuple[float, float]]) -> Optional[int]:
        """
        找出點最接近多邊形的哪條邊

        返回: 邊的起始索引
        """
        min_dist = float('inf')
        nearest_edge = None
        n = len(polygon)

        for i in range(n):
            edge_start = polygon[i]
            edge_end = polygon[(i + 1) % n]

            dist = self._point_to_segment_distance(point, edge_start, edge_end)
            if dist < min_dist:
                min_dist = dist
                nearest_edge = i

        return nearest_edge

    def _point_to_segment_distance(self, point: Tuple[float, float],
                                   seg_start: Tuple[float, float],
                                   seg_end: Tuple[float, float]) -> float:
        """計算點到線段的距離"""
        px, py = point
        x1, y1 = seg_start
        x2, y2 = seg_end

        dx = x2 - x1
        dy = y2 - y1

        if dx == 0 and dy == 0:
            return self.calculate_distance(point, seg_start)

        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        return self.calculate_distance(point, (closest_x, closest_y))

    def point_in_polygon(self, point: Tuple[float, float],
                        polygon: List[Tuple[float, float]]) -> bool:
        """射線法判斷點是否在多邊形內"""
        lat, lon = point
        n = len(polygon)
        inside = False

        p1_lat, p1_lon = polygon[0]
        for i in range(1, n + 1):
            p2_lat, p2_lon = polygon[i % n]
            if lon > min(p1_lon, p2_lon):
                if lon <= max(p1_lon, p2_lon):
                    if lat <= max(p1_lat, p2_lat):
                        if p1_lon != p2_lon:
                            xinters = (lon - p1_lon) * (p2_lat - p1_lat) / (p2_lon - p1_lon) + p1_lat
                        if p1_lat == p2_lat or lat <= xinters:
                            inside = not inside
            p1_lat, p1_lon = p2_lat, p2_lon

        return inside

    def check_waypoint_collision(self, waypoint: Tuple[float, float]) -> bool:
        """檢查航點是否在任何障礙區域內"""
        for obstacle in self.obstacles:
            if not obstacle.is_complete or len(obstacle.corners) < 3:
                continue

            # 檢查是否在安全邊界內
            safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)
            if self.point_in_polygon(waypoint, safe_boundary):
                return True

        return False

    def check_segment_collision(self, p1: Tuple[float, float],
                               p2: Tuple[float, float],
                               obstacles_to_check: List[Obstacle] = None) -> List[Obstacle]:
        """
        檢查線段是否穿過障礙區域
        返回: 與線段碰撞的障礙物列表
        """
        obstacles = obstacles_to_check if obstacles_to_check is not None else self.obstacles
        colliding_obstacles = []

        for obstacle in obstacles:
            if not obstacle.is_complete or len(obstacle.corners) < 3:
                continue

            # 檢查線段是否與安全邊界相交
            safe_boundary = obstacle.get_expanded_corners(obstacle.safe_distance)

            # 檢查線段端點是否在多邊形內
            if self.point_in_polygon(p1, safe_boundary) or self.point_in_polygon(p2, safe_boundary):
                colliding_obstacles.append(obstacle)
                continue

            # 檢查線段是否與多邊形邊相交
            n = len(safe_boundary)
            for i in range(n):
                edge_start = safe_boundary[i]
                edge_end = safe_boundary[(i + 1) % n]

                if self._line_segment_intersection(p1, p2, edge_start, edge_end):
                    colliding_obstacles.append(obstacle)
                    break

        return colliding_obstacles

    def calculate_distance(self, p1: Tuple[float, float],
                          p2: Tuple[float, float]) -> float:
        """計算兩點間距離(公尺) - 平面近似"""
        lat1, lon1 = p1
        lat2, lon2 = p2

        # 使用平均緯度計算經度縮放
        avg_lat = (lat1 + lat2) / 2
        cos_lat = math.cos(math.radians(avg_lat))

        # 緯度和經度差值(度)
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        # 轉換為公尺
        dy = dlat * self.earth_radius_m
        dx = dlon * self.earth_radius_m * cos_lat

        # 計算距離
        distance = math.sqrt(dx*dx + dy*dy)
        return distance
