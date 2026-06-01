from setuptools import setup
from glob import glob

package_name = 'gripper_aperture_estimator'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # NOTE: you must add this line to use launch files
        # Instruct colcon to copy launch files during package build
        ('share/' + package_name + '/launch', glob('launch/*.launch'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'data_collector = gripper_aperture_estimator.data_collector:main',
            'sweep_gripper = gripper_aperture_estimator.sweep_gripper:main',
            'sweep_and_roam = gripper_aperture_estimator.sweep_and_roam:main',
            'live_predictor = gripper_aperture_estimator.live_predictor:main',
        ],
    },
)
