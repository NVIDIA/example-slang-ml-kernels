// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "imgui-util.h"

ImGuiKey toImGuiKey(platform::KeyCode key)
{
    switch (key)
    {
    case platform::KeyCode::Tab:
        return ImGuiKey_Tab;
    case platform::KeyCode::Left:
        return ImGuiKey_LeftArrow;
    case platform::KeyCode::Right:
        return ImGuiKey_RightArrow;
    case platform::KeyCode::Up:
        return ImGuiKey_UpArrow;
    case platform::KeyCode::Down:
        return ImGuiKey_DownArrow;
    case platform::KeyCode::PageUp:
        return ImGuiKey_PageUp;
    case platform::KeyCode::PageDown:
        return ImGuiKey_PageDown;
    case platform::KeyCode::Home:
        return ImGuiKey_Home;
    case platform::KeyCode::End:
        return ImGuiKey_End;
    case platform::KeyCode::Insert:
        return ImGuiKey_Insert;
    case platform::KeyCode::Delete:
        return ImGuiKey_Delete;
    case platform::KeyCode::Backspace:
        return ImGuiKey_Backspace;
    case platform::KeyCode::Space:
        return ImGuiKey_Space;
    case platform::KeyCode::Return:
        return ImGuiKey_Enter;
    case platform::KeyCode::Escape:
        return ImGuiKey_Escape;
    case platform::KeyCode::A:
        return ImGuiKey_A;
    case platform::KeyCode::B:
        return ImGuiKey_B;
    case platform::KeyCode::C:
        return ImGuiKey_C;
    case platform::KeyCode::D:
        return ImGuiKey_D;
    case platform::KeyCode::E:
        return ImGuiKey_E;
    case platform::KeyCode::F:
        return ImGuiKey_F;
    case platform::KeyCode::G:
        return ImGuiKey_G;
    case platform::KeyCode::H:
        return ImGuiKey_H;
    case platform::KeyCode::I:
        return ImGuiKey_I;
    case platform::KeyCode::J:
        return ImGuiKey_J;
    case platform::KeyCode::K:
        return ImGuiKey_K;
    case platform::KeyCode::L:
        return ImGuiKey_L;
    case platform::KeyCode::M:
        return ImGuiKey_M;
    case platform::KeyCode::N:
        return ImGuiKey_N;
    case platform::KeyCode::O:
        return ImGuiKey_O;
    case platform::KeyCode::P:
        return ImGuiKey_P;
    case platform::KeyCode::Q:
        return ImGuiKey_Q;
    case platform::KeyCode::R:
        return ImGuiKey_R;
    case platform::KeyCode::S:
        return ImGuiKey_S;
    case platform::KeyCode::T:
        return ImGuiKey_T;
    case platform::KeyCode::U:
        return ImGuiKey_U;
    case platform::KeyCode::V:
        return ImGuiKey_V;
    case platform::KeyCode::W:
        return ImGuiKey_W;
    case platform::KeyCode::X:
        return ImGuiKey_X;
    case platform::KeyCode::Y:
        return ImGuiKey_Y;
    case platform::KeyCode::Z:
        return ImGuiKey_Z;
    case platform::KeyCode::Key0:
        return ImGuiKey_0;
    case platform::KeyCode::Key1:
        return ImGuiKey_1;
    case platform::KeyCode::Key2:
        return ImGuiKey_2;
    case platform::KeyCode::Key3:
        return ImGuiKey_3;
    case platform::KeyCode::Key4:
        return ImGuiKey_4;
    case platform::KeyCode::Key5:
        return ImGuiKey_5;
    case platform::KeyCode::Key6:
        return ImGuiKey_6;
    case platform::KeyCode::Key7:
        return ImGuiKey_7;
    case platform::KeyCode::Key8:
        return ImGuiKey_8;
    case platform::KeyCode::Key9:
        return ImGuiKey_9;
    case platform::KeyCode::F1:
        return ImGuiKey_F1;
    case platform::KeyCode::F2:
        return ImGuiKey_F2;
    case platform::KeyCode::F3:
        return ImGuiKey_F3;
    case platform::KeyCode::F4:
        return ImGuiKey_F4;
    case platform::KeyCode::F5:
        return ImGuiKey_F5;
    case platform::KeyCode::F6:
        return ImGuiKey_F6;
    case platform::KeyCode::F7:
        return ImGuiKey_F7;
    case platform::KeyCode::F8:
        return ImGuiKey_F8;
    case platform::KeyCode::F9:
        return ImGuiKey_F9;
    case platform::KeyCode::F10:
        return ImGuiKey_F10;
    case platform::KeyCode::F11:
        return ImGuiKey_F11;
    case platform::KeyCode::F12:
        return ImGuiKey_F12;
    default:
        return ImGuiKey_None;
    }
}

static void updateModifierKeys(ImGuiIO& io, platform::ButtonState::Enum buttons)
{
    bool ctrl = (buttons & platform::ButtonState::Control) != 0;
    bool shift = (buttons & platform::ButtonState::Shift) != 0;
    bool alt = (buttons & platform::ButtonState::Alt) != 0;
    io.AddKeyEvent(ImGuiKey_LeftCtrl, ctrl);
    io.AddKeyEvent(ImGuiKey_LeftShift, shift);
    io.AddKeyEvent(ImGuiKey_LeftAlt, alt);
    io.AddKeyEvent(ImGuiMod_Ctrl, ctrl);
    io.AddKeyEvent(ImGuiMod_Shift, shift);
    io.AddKeyEvent(ImGuiMod_Alt, alt);
}

void setupImGuiInputCallbacks(platform::Window* window)
{
    window->events.focus = []() { ImGui::GetIO().AddFocusEvent(true); };
    window->events.lostFocus = []() { ImGui::GetIO().AddFocusEvent(false); };
    window->events.keyDown = [](platform::KeyEventArgs& args)
    {
        auto& io = ImGui::GetIO();
        ImGuiKey key = toImGuiKey(args.key);
        if (key != ImGuiKey_None)
            io.AddKeyEvent(key, true);
        updateModifierKeys(io, args.buttons);
    };
    window->events.keyUp = [](platform::KeyEventArgs& args)
    {
        auto& io = ImGui::GetIO();
        ImGuiKey key = toImGuiKey(args.key);
        if (key != ImGuiKey_None)
            io.AddKeyEvent(key, false);
        updateModifierKeys(io, args.buttons);
    };
    window->events.keyPress = [](platform::KeyEventArgs& args)
    {
        if (args.keyChar != 0)
            ImGui::GetIO().AddInputCharacter((unsigned int)args.keyChar);
    };
    window->events.mouseMove = [](platform::MouseEventArgs args)
    { ImGui::GetIO().AddMousePosEvent((float)args.x, (float)args.y); };
    window->events.mouseDown = [window](platform::MouseEventArgs args)
    {
        auto& io = ImGui::GetIO();
        io.AddMousePosEvent((float)args.x, (float)args.y);
        platform::captureMouse(window);
        if (args.buttons & platform::ButtonState::LeftButton)
            io.AddMouseButtonEvent(0, true);
        if (args.buttons & platform::ButtonState::RightButton)
            io.AddMouseButtonEvent(1, true);
        if (args.buttons & platform::ButtonState::MiddleButton)
            io.AddMouseButtonEvent(2, true);
    };
    window->events.mouseUp = [](platform::MouseEventArgs args)
    {
        auto& io = ImGui::GetIO();
        io.AddMousePosEvent((float)args.x, (float)args.y);
        platform::releaseMouseCapture();
        io.AddMouseButtonEvent(0, (args.buttons & platform::ButtonState::LeftButton) != 0);
        io.AddMouseButtonEvent(1, (args.buttons & platform::ButtonState::RightButton) != 0);
        io.AddMouseButtonEvent(2, (args.buttons & platform::ButtonState::MiddleButton) != 0);
    };
    window->events.mouseWheel = [](platform::MouseEventArgs args)
    { ImGui::GetIO().AddMouseWheelEvent(0.0f, (float)args.delta / 120.0f); };
}
