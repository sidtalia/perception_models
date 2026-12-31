import os
from glob import glob

from setuptools import find_packages, setup

package_name = "perception_models"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml", "README.md"]),
        (
            os.path.join("share", package_name, "dora"),
            glob("dora/*"),
        ),
        (
            os.path.join("lib", package_name),
            [
                "scripts/trt_common.sh",
                "scripts/install_deps.sh",
                "scripts/dora_rgb_source",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hound",
    maintainer_email="hound@todo.todo",
    description="YOLOE dora node, message format and TensorRT engines.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "dora_rgb_source = perception_models.dora_rgb_source:main",
        ],
    },
)
