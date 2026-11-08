-- 说话语言切换插件（change_voice_language）
-- 只切 TTS 音色，可选语言固定为「普通话」与「闽南语」

SET @data_exists = (SELECT COUNT(*) FROM ai_model_provider WHERE id = 'SYSTEM_PLUGIN_CHANGE_VOICE_LANGUAGE');
SET @sql = IF(
    @data_exists = 0,
    'INSERT INTO `ai_model_provider` (`id`, `model_type`, `provider_code`, `name`, `fields`, `sort`, `creator`, `create_date`, `updater`, `update_date`) VALUES (''SYSTEM_PLUGIN_CHANGE_VOICE_LANGUAGE'', ''Plugin'', ''change_voice_language'', ''说话语言切换'', ''[{"key": "voices", "type": "string", "label": "语种→音色，形如 普通话=xxx;闽南语=yyy", "default": "闽南语=longanmin_v3"}, {"key": "default_voice", "type": "string", "label": "恢复默认时使用的音色", "default": ""}]'', 90, 1988490863118454785, NOW(), 1988490863118454785, NOW())',
    'SELECT ''data already exists, skip'' AS msg');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;
