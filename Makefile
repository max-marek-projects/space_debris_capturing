SHELL := /bin/bash
WORKDIR = .
ROOT := $(CURDIR)
ROS_DISTRO ?= jazzy
ROS_WS ?= $(abspath $(ROOT)/../..)
ROS_SETUP := /opt/ros/$(ROS_DISTRO)/setup.bash
ROS_ENV = source "$(ROS_SETUP)" && source "$(ROS_WS)/install/local_setup.bash"
RVIZ ?= true
CONTROLLERS ?= true
WORLD ?= empty.world
LAUNCH_ARGS ?=

PYTHON ?= $(ROOT)/.venv/bin/python

.PHONY: help demo lint style typecheck format test check lint-fix build run gazebo launch-args

help:
	@echo "make build        Build the four DRS packages in $(ROS_WS)"
	@echo "make run          Build and launch Gazebo, ros2_control and RViz"
	@echo "make gazebo       Build and launch the standalone Gazebo simulation"
	@echo "make launch-args  List integrated launch arguments"
	@echo "make demo         Run the numerical model without ROS or motor catalogs"
	@echo "make style        Check formatting and Ruff rules without ROS"
	@echo "make typecheck    Check types using the installed ROS packages"
	@echo "make check        Run lint, type checks and tests"
	@echo "make test         Run the numerical tests"
	@echo "make format       Format Python code"
	@echo "make lint-fix     Format, fix lint issues and check types"
	@echo "Options: RVIZ=false CONTROLLERS=false WORLD=empty.world LAUNCH_ARGS='x:=1.0'"

demo:
	mkdir -p generated/demo
	cd generated/demo && MPLBACKEND=Agg PYTHONPATH="$(ROOT)/drs_moveit" "$(PYTHON)" -m drs_moveit.demo

format:
	"$(PYTHON)" -m ruff format $(WORKDIR)

lint: style typecheck

style:
	"$(PYTHON)" -m ruff format --check $(WORKDIR)
	"$(PYTHON)" -m ruff check $(WORKDIR)

typecheck:
	@source "$(ROS_SETUP)" && \
		"$(PYTHON)" -m mypy $(WORKDIR) && \
		"$(PYTHON)" -m ty check $(WORKDIR)

lint-fix: format
	"$(PYTHON)" -m ruff check --fix --no-unsafe-fixes $(WORKDIR)
	$(MAKE) lint

test:
	MPLBACKEND=Agg "$(PYTHON)" -m pytest -q

check: lint test

build:
	@source "$(ROS_SETUP)" && cd "$(ROS_WS)" && \
		/usr/bin/colcon build --symlink-install --paths "$(ROOT)"/drs_{description,gazebo,manipulator,moveit} \
			--cmake-args -DPython3_EXECUTABLE=/usr/bin/python3

run: build
	@$(ROS_ENV) && exec ros2 launch drs_moveit drs_manipulator_gazebo.launch.py \
		use_rviz:=$(RVIZ) load_controllers:=$(CONTROLLERS) world_file:="$(WORLD)" $(LAUNCH_ARGS)

gazebo: build
	@$(ROS_ENV) && exec ros2 launch drs_gazebo drs_gazebo.launch.py use_rviz:=$(RVIZ) $(LAUNCH_ARGS)

launch-args: build
	@$(ROS_ENV) && exec ros2 launch drs_moveit drs_manipulator_gazebo.launch.py --show-args
