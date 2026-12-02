# 来源与第三方依赖

本交接副本来自同一R1项目，未给全部项目另行授予开源许可证。仓库默认私有；对外开源前由所有者确认代码及图片权利。

- `baseline/`是原项目冻结运行依赖，保留源码及其原有声明。
- `vendor/`保留现有项目的USB/Wi-Fi接入代码、pyserial3.5源码、dist-info与provenance；pyserial采用BSD许可证，见https://github.com/pyserial/pyserial/blob/master/LICENSE.txt 。
- numpy、OpenCV、Pillow、Shapely、Pydantic及其间接依赖通过pip安装，未打包其二进制发行物，许可证以各上游包为准。
- 随包实车图像及检测日志用于本项目共同开发；没有上传GitHub登录凭据、本机Python环境或原完整发布包。
