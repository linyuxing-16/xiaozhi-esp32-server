package xiaozhi.modules.config.service.impl;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyMap;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import xiaozhi.common.redis.RedisKeys;
import xiaozhi.common.redis.RedisUtils;
import xiaozhi.modules.agent.dao.AgentVoicePrintDao;
import xiaozhi.modules.agent.service.AgentContextProviderService;
import xiaozhi.modules.agent.service.AgentMcpAccessPointService;
import xiaozhi.modules.agent.service.AgentPluginMappingService;
import xiaozhi.modules.agent.service.AgentService;
import xiaozhi.modules.agent.service.AgentTemplateService;
import xiaozhi.modules.correctword.service.CorrectWordFileService;
import xiaozhi.modules.device.service.DeviceService;
import xiaozhi.modules.model.service.ModelConfigService;
import xiaozhi.modules.sys.dto.SysParamsDTO;
import xiaozhi.modules.sys.service.SysParamsService;
import xiaozhi.modules.timbre.service.TimbreService;
import xiaozhi.modules.voiceclone.service.VoiceCloneService;

class ConfigServiceImplTest {

    @Test
    void cachedServerConfigIsCheckedAsAStringKeyedMapWithoutChangingNestedValues() {
        RedisUtils redisUtils = mock(RedisUtils.class);
        Map<String, Object> nested = new HashMap<>();
        nested.put("enabled", true);
        Map<String, Object> cached = new HashMap<>();
        cached.put("features", nested);
        when(redisUtils.get(RedisKeys.getServerConfigKey())).thenReturn(cached);

        ConfigServiceImpl service = newService(mock(SysParamsService.class), redisUtils);

        Map<String, Object> result = service.getConfig(true);

        assertNotSame(cached, result);
        assertSame(nested, result.get("features"));
        assertEquals(true, ((Map<?, ?>) result.get("features")).get("enabled"));
    }

    @Test
    void nestedSystemParametersStillShareAndPopulateTheSameConfigBranch() {
        SysParamsService sysParamsService = mock(SysParamsService.class);
        SysParamsDTO enabled = parameter("server.features.enabled", "true", "boolean");
        SysParamsDTO labels = parameter("server.features.labels", "first;second", "array");
        when(sysParamsService.list(anyMap())).thenReturn(List.of(enabled, labels));
        ConfigServiceImpl service = newService(sysParamsService, mock(RedisUtils.class));
        Map<String, Object> config = new HashMap<>();

        Object returned = ReflectionTestUtils.invokeMethod(service, "buildConfig", config);

        assertSame(config, returned);
        Map<?, ?> server = assertInstanceOf(Map.class, config.get("server"));
        Map<?, ?> features = assertInstanceOf(Map.class, server.get("features"));
        assertEquals(true, features.get("enabled"));
        assertEquals(List.of("first", "second"), features.get("labels"));
    }

    @Test
    void buildVoiceprintConfigSendsAgentIdAndUnknownMode() {
        SysParamsService sysParamsService = mock(SysParamsService.class);
        when(sysParamsService.getValue("server.voice_print", true))
                .thenReturn("http://192.168.1.25:8003/voiceprint/health?key=k");
        when(sysParamsService.getValue("server.voiceprint_unknown_mode", true))
                .thenReturn("cluster");
        when(sysParamsService.getValue("server.voiceprint_unknown_threshold", true))
                .thenReturn("0.6");
        when(sysParamsService.getValue("server.voiceprint_similarity_threshold", true))
                .thenReturn("0.45");
        AgentVoicePrintDao voicePrintDao = mock(AgentVoicePrintDao.class);
        when(voicePrintDao.selectList(any())).thenReturn(List.of());
        ConfigServiceImpl service = newServiceWithVoicePrints(sysParamsService, voicePrintDao);
        Map<String, Object> result = new HashMap<>();

        ReflectionTestUtils.invokeMethod(service, "buildVoiceprintConfig", "agent-1", result);

        Map<?, ?> voiceprint = assertInstanceOf(Map.class, result.get("voiceprint"));
        // 作用域键必须下发，否则服务端无法按智能体隔离自动编号
        assertEquals("agent-1", voiceprint.get("agent_id"));
        assertEquals("cluster", voiceprint.get("unknown_mode"));
        assertEquals(0.6, voiceprint.get("unknown_threshold"));
        assertEquals(0.45, voiceprint.get("similarity_threshold"));
        // 一个已注册声纹都没有时，cluster 模式仍要下发配置（否则服务端不会初始化声纹）
        assertEquals(List.of(), voiceprint.get("speakers"));
    }

    @Test
    void buildVoiceprintConfigSkipsWhenNoVoiceprintsAndModeOff() {
        SysParamsService sysParamsService = mock(SysParamsService.class);
        when(sysParamsService.getValue("server.voice_print", true))
                .thenReturn("http://192.168.1.25:8003/voiceprint/health?key=k");
        when(sysParamsService.getValue("server.voiceprint_unknown_mode", true))
                .thenReturn("off");
        AgentVoicePrintDao voicePrintDao = mock(AgentVoicePrintDao.class);
        when(voicePrintDao.selectList(any())).thenReturn(List.of());
        ConfigServiceImpl service = newServiceWithVoicePrints(sysParamsService, voicePrintDao);
        Map<String, Object> result = new HashMap<>();

        ReflectionTestUtils.invokeMethod(service, "buildVoiceprintConfig", "agent-1", result);

        // off 模式维持历史行为：没有已注册声纹就完全不启用声纹功能
        assertNull(result.get("voiceprint"));
    }

    @Test
    void buildVoiceprintConfigDefaultsUnknownModeToOff() {
        SysParamsService sysParamsService = mock(SysParamsService.class);
        when(sysParamsService.getValue("server.voice_print", true))
                .thenReturn("http://192.168.1.25:8003/voiceprint/health?key=k");
        when(sysParamsService.getValue("server.voiceprint_unknown_mode", true))
                .thenReturn("bogus-value");
        AgentVoicePrintDao voicePrintDao = mock(AgentVoicePrintDao.class);
        when(voicePrintDao.selectList(any())).thenReturn(List.of());
        ConfigServiceImpl service = newServiceWithVoicePrints(sysParamsService, voicePrintDao);
        Map<String, Object> result = new HashMap<>();

        ReflectionTestUtils.invokeMethod(service, "buildVoiceprintConfig", "agent-1", result);

        assertNull(result.get("voiceprint"), "非法模式应回落到 off");
    }

    private static SysParamsDTO parameter(String code, String value, String type) {
        SysParamsDTO parameter = new SysParamsDTO();
        parameter.setParamCode(code);
        parameter.setParamValue(value);
        parameter.setValueType(type);
        return parameter;
    }

    private static ConfigServiceImpl newService(SysParamsService sysParamsService, RedisUtils redisUtils) {
        return newServiceWithVoicePrints(sysParamsService, redisUtils, mock(AgentVoicePrintDao.class));
    }

    private static ConfigServiceImpl newServiceWithVoicePrints(
            SysParamsService sysParamsService, AgentVoicePrintDao voicePrintDao) {
        return newServiceWithVoicePrints(sysParamsService, mock(RedisUtils.class), voicePrintDao);
    }

    private static ConfigServiceImpl newServiceWithVoicePrints(
            SysParamsService sysParamsService,
            RedisUtils redisUtils,
            AgentVoicePrintDao voicePrintDao) {
        return new ConfigServiceImpl(
                sysParamsService,
                mock(DeviceService.class),
                mock(ModelConfigService.class),
                mock(AgentService.class),
                mock(AgentTemplateService.class),
                redisUtils,
                mock(TimbreService.class),
                mock(AgentPluginMappingService.class),
                mock(AgentMcpAccessPointService.class),
                mock(AgentContextProviderService.class),
                mock(VoiceCloneService.class),
                voicePrintDao,
                mock(CorrectWordFileService.class));
    }
}
