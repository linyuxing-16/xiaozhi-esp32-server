from types import SimpleNamespace

from core.providers.tools.device_mcp.mcp_executor import DeviceMCPExecutor


CAMERA_TOOL = {
    "type": "function",
    "function": {"name": "self_camera_take_photo"},
}
OTHER_TOOL = {
    "type": "function",
    "function": {"name": "self.screen.set_theme"},
}


class FakeMCPClient:
    def get_available_tools(self):
        return [CAMERA_TOOL, OTHER_TOOL]


def _executor(video_session):
    conn = SimpleNamespace(
        mcp_client=FakeMCPClient(),
        video_session=video_session,
    )
    return DeviceMCPExecutor(conn)


def test_camera_mcp_tool_is_hidden_when_video_session_is_active():
    tools = _executor(video_session=object()).get_tools()

    assert "self_camera_take_photo" not in tools
    assert "self.screen.set_theme" in tools


def test_camera_mcp_tool_remains_available_without_video_session():
    tools = _executor(video_session=None).get_tools()

    assert "self_camera_take_photo" in tools
    assert "self.screen.set_theme" in tools
