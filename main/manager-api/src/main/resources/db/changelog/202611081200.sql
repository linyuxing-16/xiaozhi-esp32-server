-- 未注册说话人自动编号：新增模式开关与聚类阈值参数
-- unknown_mode: off 关闭（历史行为，统一返回"未知说话人"）/ cluster 自动聚类编号
-- unknown_threshold: 自动聚类阈值，必须高于 similarity_threshold（服务端会再钳制一次）
DELETE FROM `sys_params` WHERE id IN (614, 615);
INSERT INTO `sys_params` (id, param_code, param_value, value_type, param_type, remark)
VALUES (614, 'server.voiceprint_unknown_mode', 'off', 'string', 1, '未注册说话人编号模式：off 关闭 / cluster 自动聚类编号');
INSERT INTO `sys_params` (id, param_code, param_value, value_type, param_type, remark)
VALUES (615, 'server.voiceprint_unknown_threshold', '0.55', 'string', 1, '未注册说话人自动聚类阈值，需高于声纹相似度阈值');
