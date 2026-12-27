TARGET := iphone:clang:latest:17.0
ARCHS = arm64
THEOS_PACKAGE_SCHEME = rootless
include $(THEOS)/makefiles/common.mk
APPLICATION_NAME = VideoEraseAI
VideoEraseAI_FILES = main.m
VideoEraseAI_FRAMEWORKS = UIKit AVFoundation CoreMedia CoreVideo CoreGraphics CoreImage CoreML Vision Photos PhotosUI UniformTypeIdentifiers
VideoEraseAI_CFLAGS = -fobjc-arc
VideoEraseAI_RESOURCE_DIRS = Resources
include $(THEOS_MAKE_PATH)/application.mk
